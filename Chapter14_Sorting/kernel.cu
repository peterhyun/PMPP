// PMPP Chapter 14: Sorting -- Exercises 1-4 (starter code, NOT solutions)
// CUDA C++17. One main(). Run with 1, 2, 3, 4, or all (default).
// Exercise descriptions follow Section 14.11, p. 347.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

#define CUDA_CHECK(call) do { \
    cudaError_t status_ = (call); \
    if (status_ != cudaSuccess) { \
        std::cerr << __FILE__ << ':' << __LINE__ << ": " \
                  << cudaGetErrorString(status_) << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

using Key = unsigned int;
static_assert(sizeof(Key) == 4, "This skeleton sorts 32-bit unsigned keys");
constexpr int BLOCK_SIZE = 256;
constexpr int E3_ITEMS_PER_THREAD = 4;
constexpr int E4_ITEMS_PER_THREAD = 4;
constexpr int E4_TILE = BLOCK_SIZE * E4_ITEMS_PER_THREAD;
constexpr int KEY_BITS = 32;

inline int ceilDiv(int n, int d) { return n / d + (n % d != 0); }

// A tiny RAII buffer for host boilerplate; no algorithms are implemented here.
template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_),
            std::max<size_t>(count, 1) * sizeof(T)));
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return ptr_; }
private:
    T* ptr_ = nullptr;
};

// ============================================================================
// EXERCISES 1-3: Shared histogram / count stage (Figures 14.9 and 14.12)
// ============================================================================
// One block owns a contiguous tile of BLOCK_SIZE * ITEMS_PER_THREAD keys.
// counts is a bucket-major table with (1 << RADIX_BITS) rows and numBlocks
// columns, flattened in row-major order. Entry [bucket][block] is the number
// of VALID input keys of that bucket in the block's tile.
// This stage only counts; local stable sorting takes place in the scatter
// stage after the global scan. That avoids materializing locally sorted keys
// in an extra global buffer across launches.
// The host initializes counts to zero before each launch.
// You can use CUB BlockScan for local scans if desired, but not DeviceRadixSort.
template<int RADIX_BITS, int ITEMS_PER_THREAD>
__global__ void radixCountKernel(const Key* inputs, unsigned int* counts,
    int N, int bitOffset, int numBlocks) {
    constexpr int NUM_BUCKETS = 1 << RADIX_BITS;
    constexpr int TILE_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int tileBegin = block * TILE_SIZE;
    __shared__ unsigned int s_counts[NUM_BUCKETS];

    // TODO (shared by Exercises 1-3):
    // - Count the valid keys belonging to each digit in this block's tile.
    // - Support ITEMS_PER_THREAD > 1 for Exercise 3.
    // - Write all NUM_BUCKETS counts in the specified bucket-major layout.
    // - Handle partial tiles without counting padding; keep barriers uniform.

    /* // Bad assumption, might not always be the case if blockDim is super small and radix is big
    if (tid < NUM_BUCKETS)
    {
        s_counts[tid] = 0;
    }
    */
	for (int bucketVal = tid; bucketVal < NUM_BUCKETS; bucketVal += BLOCK_SIZE)
	{
		s_counts[bucketVal] = 0;
	}

    __syncthreads();

	// Find which bucket this input belongs to
    // Coalesced loading!
	const int bitmask = (NUM_BUCKETS - 1); // 0b11...1 form
    unsigned int activeMask = 0xffffffff;
    for (int i = tid ; i < TILE_SIZE; i += BLOCK_SIZE)
    {
        int inputIdx = tileBegin + i;
        bool isValid = inputIdx < N;
        activeMask = __ballot_sync(activeMask, isValid);

        if (!isValid)
        {
            break;
		}
		const int inputBitMasked = (inputs[inputIdx] >> bitOffset) & bitmask;
        /* // Correct, but let's optimize it with warp aggregation!
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> s_counts_inputBitMasked_ref(s_counts[inputBitMasked]);
        s_counts_inputBitMasked_ref.fetch_add(1, cuda::memory_order_relaxed);
        */
        unsigned int matches = __match_any_sync(activeMask, inputBitMasked);
        int leader = __ffs(matches) - 1;
        int count = __popc(matches);

        // Each leader of the warp does the warp-aggregate atomic update
        if (tid % 32 == leader)
        {
            atomicAdd(&s_counts[inputBitMasked], count);
        }
    }
    __syncthreads();

    for (int bucketVal = tid; bucketVal < NUM_BUCKETS; bucketVal += BLOCK_SIZE)
    {
        int countsArrayIdx = numBlocks * bucketVal + block;
        // counts[countsArrayIdx] += s_counts[bucketVal];
        counts[countsArrayIdx] = s_counts[bucketVal]; // Accumulating (+=) is wrong!!! Cause each slot has it's own dedicated one for each bucket & block combo
    }
}

// ============================================================================
// EXERCISE 1: Extend Fig. 14.7 using shared memory to improve coalescing
// ============================================================================
// One-bit radix, one key per thread. The scan of the count table has already
// been performed by the host using CUB DeviceScan::ExclusiveSum.
// offsets has exactly the same layout as counts; each entry is an absolute
// destination of that block's bucket in the global output.
__global__ void radixScatterE1(const Key* inputs, Key* output,
    const unsigned int* counts,
    const unsigned int* offsets,
    int N, int bitOffset, int numBlocks) {
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int tileBegin = block * BLOCK_SIZE;
    const int i = tileBegin + tid;
    __shared__ Key s_keys[BLOCK_SIZE];

    // TODO:
    // 1. Load the tile's valid keys into shared memory (coalesced loads). <- Ermm I feel like you don't need to yet
	int isValidThread = i < N ? 1 : 0;
    int input = isValidThread ? inputs[i] : 0;

    // KEY: How are you gonna deal with INVALID ones?
    int numInvalidEntries = (tileBegin + BLOCK_SIZE < N) ? 0 : tileBegin + BLOCK_SIZE - N;
    // This can be simplified to int numValidEntries = min(BLOCK_SIZE, N - tileBegin);

    // 2. Perform a stable local one-bit radix sort in shared memory.
    //    Add shared arrays / CUB BlockScan storage as needed.
    int bitMasked = (input >> bitOffset) & 0b1;
	using BlockScan = cub::BlockScan<int, BLOCK_SIZE>;
	__shared__ BlockScan::TempStorage scanStorage;

    int numOnesBeforeMe;
    int totalNumOnesInBlock;
    BlockScan(scanStorage).ExclusiveSum(bitMasked, numOnesBeforeMe, totalNumOnesInBlock);

    // I missed this check here, without it invalid ones can overwrite valid inputs stored in shared memory
    int localOneBucketStartOffset = BLOCK_SIZE - numInvalidEntries - totalNumOnesInBlock;
    if (isValidThread)
    {
        int localOffset = (bitMasked == 0b1) ? localOneBucketStartOffset + numOnesBeforeMe : (tid - numOnesBeforeMe);
        s_keys[localOffset] = input;
    }
    __syncthreads();
    
    // 3. Cooperatively write the local zero and one buckets to their global
    //    destinations, using counts and offsets. Neighboring lanes should
    //    write neighboring addresses within each bucket.
    if (isValidThread)
    {
        // This is important!! If you just use bitMasked it is outdated.
        int newBitMasked = (s_keys[tid] >> bitOffset) & 0b1;
        int globalOffset = offsets[numBlocks * newBitMasked + block];
        // STUCK here before, how do I get this without doing another exclusive scan?
        int localOffset = (newBitMasked == 0b1) ? tid - localOneBucketStartOffset : tid;
        output[globalOffset + localOffset] = s_keys[tid];
    }
}

// ============================================================================
// EXERCISE 2: Extend Fig. 14.7 to work for a multi-bit radix
// ============================================================================
// Implement the approach from Section 14.7 / Figures 14.11-14.12:
// RADIX_BITS consecutive stable local one-bit sorts, followed by one global
// bucket scatter for the entire digit. The host performs one global scan
// per multi-bit pass, not one per bit.
template<int RADIX_BITS>
__global__ void radixScatterE2(const Key* inputs, Key* output,
    const unsigned int* counts,
    const unsigned int* offsets,
    int N, int bitOffset, int numBlocks) {
    constexpr int NUM_BUCKETS = 1 << RADIX_BITS;
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int tileBegin = block * BLOCK_SIZE;
    const int i = tileBegin + tid;
	__shared__ Key s_keys[BLOCK_SIZE];

    // TODO:
    // - Coalesced tile load; stable local radix sort of the selected digit.
    // - Use the block's NUM_BUCKETS counts and global offsets to scatter.
    // - Preserve the order of equal-digit keys from the previous pass.
    // - Support both 2-bit and 4-bit radix configurations.
    // Add shared scratch arrays / block scan storage as necessary.

	int isValidThread = i < N ? 1 : 0;
	s_keys[tid] = isValidThread ? inputs[i] : 0;
    __syncthreads();

	// 1. Sorting in the shared memory level (1 bit at a time!)
	const int bitMask = NUM_BUCKETS - 1;
    __shared__ int localBucketStartOffsets[NUM_BUCKETS]; // This has to be shared due to how I assign it later
    {
        int numValidEntries = min(BLOCK_SIZE, N - tileBegin);

        // This time, need to do it 1 bit at a time!
        for (int perDigitIter = 0; perDigitIter < RADIX_BITS; perDigitIter++)
        {
            int inputFromSharedMemory = s_keys[tid];
            int bitMasked = (inputFromSharedMemory >> (bitOffset + perDigitIter)) & 0b1;
            using BlockScan = cub::BlockScan<int, BLOCK_SIZE>;
            __shared__ BlockScan::TempStorage scanStorage;

            int numOnesBeforeMe;
            int totalNumOnesInBlock;
            BlockScan(scanStorage).ExclusiveSum(bitMasked, numOnesBeforeMe, totalNumOnesInBlock);

            __syncthreads();

            int localOneBucketStartOffset = numValidEntries - totalNumOnesInBlock;
            if (isValidThread)
            {
                int localOffset = (bitMasked == 0b1) ? localOneBucketStartOffset + numOnesBeforeMe : (tid - numOnesBeforeMe);
                s_keys[localOffset] = inputFromSharedMemory;
            }
            __syncthreads();
        }

        // Initialize localBucketStartOffsets. Beware of cases where bucket 00, 01 doesn't exist for example, and starts with 10
        // Notice how I didn't use counts lol idk why llm thought it would be a good idea to pass it in, my method is way more efficient.
        if (tid > 0)
        {
            if (isValidThread)
            {
                int currentBitMasked = (s_keys[tid] >> bitOffset) & bitMask;
                int previousBitMasked = (s_keys[tid - 1] >> bitOffset) & bitMask;
                if (previousBitMasked != currentBitMasked)
                {
                    localBucketStartOffsets[currentBitMasked] = tid;
                }
            }
        }
        else // tid == 0
		{
			int currentBitMasked = (s_keys[0] >> bitOffset) & bitMask;
            localBucketStartOffsets[currentBitMasked] = 0; // You CANT do localxxx[0] = 0
        }
        __syncthreads();
    }

	// 3. Cooperatively write the local zero and one buckets to their global
	//    destinations, using counts and offsets. Neighboring lanes should
	//    write neighboring addresses within each bucket.
	if (isValidThread)
	{
		int newBitMasked = (s_keys[tid] >> bitOffset) & bitMask;
		int globalOffset = offsets[numBlocks * newBitMasked + block];
		int localOffset = tid - localBucketStartOffsets[newBitMasked];
		output[globalOffset + localOffset] = s_keys[tid];
	}
}

// ============================================================================
// EXERCISE 3: Thread coarsening to improve memory coalescing
// ============================================================================
// Section 14.8, Fig. 14.13: fewer blocks, more keys per block.
// We use a 2-bit radix, as in the figure. The logical tile is larger than
// the physical block; 256 threads collectively handle 1024 keys by default.
// Keep global accesses coalesced AND preserve the original order of keys
// inside the tile, even if your register layout is not in input order.
template<int RADIX_BITS, int ITEMS_PER_THREAD>
__global__ void radixScatterE3(const Key* inputs, Key* output,
    const unsigned int* counts,
    const unsigned int* offsets,
    int N, int bitOffset, int numBlocks) {
    constexpr int NUM_BUCKETS = 1 << RADIX_BITS;
    constexpr int TILE_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int tileBegin = block * TILE_SIZE;
    __shared__ Key s_keys[TILE_SIZE];

    // TODO:
    // - Load multiple keys per thread, keeping loads coalesced.
    // - Implement a stable local radix sort across the ENTIRE tile, not
    //   independent per-thread sorts. Add shared scratch as required.
    // - Cooperatively write larger local buckets to the global output.
    // - Handle incomplete tiles without emitting padding.
    // Consider how you will scan multiple items per thread while preserving
    // logical input order. You may reuse CUB BlockScan or your own scan.

    // Coalesced load
    for (int i = tid; i < TILE_SIZE; i += BLOCK_SIZE)
    {
        int inputsIdx = tileBegin + i;
        s_keys[i] = (inputsIdx < N) ? inputs[inputsIdx] : 0;
    }
	__syncthreads();

	// We need this to check if the thread and it's coarsened range is covering the data elements
	// Each thread covers ITEMS_PER_THREAD sequential data elements
	int isThreadCoveringValidRange[ITEMS_PER_THREAD] = { 0 };
    for (int i = 0; i < ITEMS_PER_THREAD; i++)
    {
        int inputsIdx = tileBegin + ITEMS_PER_THREAD * tid + i;
        isThreadCoveringValidRange[i] = (inputsIdx < N) ? 1 : 0;
    }

	// 1. Sorting in the shared memory level (1 bit at a time!)
	const int bitMask = NUM_BUCKETS - 1;
	__shared__ int localBucketStartOffsets[NUM_BUCKETS]; // This has to be shared due to how I assign it later
	{
		int numValidEntries = min(TILE_SIZE, N - tileBegin);

		// This time, need to do it 1 bit at a time!
		for (int perDigitIter = 0; perDigitIter < RADIX_BITS; perDigitIter++)
		{
            int inputsFromSharedMem[ITEMS_PER_THREAD];
            int bits[ITEMS_PER_THREAD];
            int prefixOnes[ITEMS_PER_THREAD];
            int totalOnesInTile;

            // Each thread is in charge of neighboring elements. Makes things WAY easier
            for (int i = 0; i < ITEMS_PER_THREAD; i++)
            {
                inputsFromSharedMem[i] = s_keys[ITEMS_PER_THREAD * tid + i];
                bits[i] = (inputsFromSharedMem[i] >> (bitOffset + perDigitIter)) & 0b1;
            }
			using BlockScan = cub::BlockScan<int, BLOCK_SIZE>;
			__shared__ BlockScan::TempStorage scanStorage;
			BlockScan(scanStorage).ExclusiveSum(bits, prefixOnes, totalOnesInTile);

			__syncthreads();

			int localOneBucketStartOffset = numValidEntries - totalOnesInTile;
			for (int i = 0; i < ITEMS_PER_THREAD; i++)
			{
                if (!isThreadCoveringValidRange[i]) // Don't do anything if you're not a valid data range
                {
                    break;
                }
				int localOffset = (bits[i] == 0b1) ? localOneBucketStartOffset + prefixOnes[i] : ((tid * ITEMS_PER_THREAD + i) - prefixOnes[i]);
				s_keys[localOffset] = inputsFromSharedMem[i];
			}
			__syncthreads();
		}

		// Initialize localBucketStartOffsets. Beware of cases where bucket 00, 01 doesn't exist for example.
        // This time, have to compare within the assigned elements of a thread & between thread boundaries
        for (int i = 0; i < ITEMS_PER_THREAD; i++)
        {
            if (!isThreadCoveringValidRange[i])
            {
                break;
            }
            int currentElementOffset = ITEMS_PER_THREAD * tid + i;
            int currentElementMasked = (s_keys[currentElementOffset] >> bitOffset) & bitMask;
            if (tid > 0 || i > 0) // Since this is comparing the current element to the previous one, it has to be tid > 0 or i > 0
            {
                int prevElementMasked = (s_keys[currentElementOffset - 1] >> bitOffset) & bitMask;
                if (prevElementMasked != currentElementMasked)
                {
                    localBucketStartOffsets[currentElementMasked] = currentElementOffset;
                }
            }
        }
		if (tid == 0)
		{
			 int currentBitMasked = (s_keys[0] >> bitOffset) & bitMask;
			 localBucketStartOffsets[currentBitMasked] = 0; // You CANT do localxxx[0] = 0
		}

		__syncthreads();
	}

	// 3. Cooperatively write the local zero and one buckets to their global
	//    destinations, using counts and offsets. Neighboring lanes should
	//    write neighboring addresses within each bucket.

    // Make sure the writes a coalesced!!!  So below is correct logically but not a coalesced write
    // Defeats the whole purpose of the sorting in shared memory if not
    for (int i = tid; i < TILE_SIZE; i += BLOCK_SIZE)
    {
        if (tileBegin + i >= N)
        {
            break;
        }
        int keyToWrite = s_keys[i];
        int newBitMasked = (keyToWrite >> bitOffset) & bitMask;
        int globalOffset = offsets[numBlocks * newBitMasked + block];
        int localOffset = i - localBucketStartOffsets[newBitMasked];
        output[globalOffset + localOffset] = keyToWrite;
    }

    /* // Not wrong but defeats the purpose : uncoalesced.
    for (int i = 0; i < ITEMS_PER_THREAD; i++)
    {
        if (!isThreadCoveringValidRange[i])
        {
            break;
        }
        int keyToWrite = s_keys[ITEMS_PER_THREAD * tid + i];
		int newBitMasked = (keyToWrite >> bitOffset) & bitMask;
		int globalOffset = offsets[numBlocks * newBitMasked + block];
		int localOffset = tid * ITEMS_PER_THREAD + i - localBucketStartOffsets[newBitMasked];
		output[globalOffset + localOffset] = keyToWrite;
    }
    */
}

// ============================================================================
// EXERCISE 4: Parallel merge sort using the merge from Chapter 13
// ============================================================================
// Reuse your Chapter 13 co-rank / merge code here. An equal key from A should
// precede an equal key from B if you implement stable merging.
__device__ int coRankE4(int k, const Key* A, int m, const Key* B, int n) {
    // TODO: paste/adapt your Chapter 13 co-rank implementation.
    return -1; // deliberately unfinished; remove before calling
}

__device__ void mergeSequentialE4(const Key* A, int m, const Key* B, int n,
    Key* C) {
    // TODO: paste/adapt your Chapter 13 sequential merge helper.
}

// Each launch merges sorted adjacent runs of length runWidth (tail may be
// shorter). Each block owns one output tile of one adjacent pair of runs.
// The host uses blocksPerPair = ceil(2 * runWidth / E4_TILE), so some blocks
// may be assigned an empty output tile near the end of the array.
// Initially runs have length 1. The host doubles runWidth on every pass.
__global__ void mergePassE4(const Key* input, Key* output, int N,
    int runWidth, int blocksPerPair) {
    const int tid = threadIdx.x;
    const int pair = blockIdx.x / blocksPerPair;
    const int tileInPair = blockIdx.x % blocksPerPair;
    const int pairBegin = pair * (2 * runWidth);
    const int remaining = N - pairBegin;
    const int m = min(runWidth, remaining);
    const int n = min(runWidth, remaining - m);
    const Key* A = input + pairBegin;
    const Key* B = A + m;
    Key* C = output + pairBegin;
    const int kBegin = tileInPair * E4_TILE;
    const int kEnd = min(kBegin + E4_TILE, m + n);
    if (kBegin >= kEnd) return; // uniform across the block

    // TODO:
    // - Reuse your parallel merge from Chapter 13 to merge the output
    //   interval [kBegin, kEnd) of A and B.
    // - Partition work among threads via co-ranking; optionally adapt the
    //   tiled/shared-memory merge implementation from Chapter 13.
    // - Handle a missing right-hand run and short final output tiles.
    // - Add shared buffers / local variables as required by your approach.
}

// ============================================================================
// PROVIDED HOST TEST HARNESS -- no need to modify below here
// ============================================================================

struct TestCase {
    std::string name;
    std::vector<Key> keys;
};

std::vector<Key> randomKeys(int n, unsigned int seed, Key mask = ~Key{ 0 }) {
    std::mt19937 rng(seed);
    std::vector<Key> keys(n);
    for (Key& key : keys) key = static_cast<Key>(rng()) & mask;
    return keys;
}

std::vector<TestCase> makeTests() {
    std::vector<TestCase> cases;
    cases.push_back({ "empty", {} });
    cases.push_back({ "single", {0xFFFFFFFFu} });
    // Figure 14.8/14.11 example, represented as unsigned keys.
    cases.push_back({ "book example", {12, 3, 6, 9, 15, 8, 5, 10,
                                     9, 6, 11, 13, 4, 10, 7, 0} });
    cases.push_back({ "unsigned extremes", {0u, 0xFFFFFFFFu, 0x80000000u,
                   1u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0u, 0x80000001u} });
    cases.push_back({ "equal keys", std::vector<Key>(BLOCK_SIZE + 3, 42u) });
    cases.push_back({ "exact block", randomKeys(BLOCK_SIZE, 21) });
    cases.push_back({ "partial block", randomKeys(BLOCK_SIZE + 13, 22) });
    cases.push_back({ "exact coarsened tile", randomKeys(BLOCK_SIZE * E3_ITEMS_PER_THREAD, 23) });
    cases.push_back({ "partial coarsened tile", randomKeys(BLOCK_SIZE * E3_ITEMS_PER_THREAD + 17, 24) });
    auto ascending = randomKeys(2049, 25, 0xFFu);
    std::sort(ascending.begin(), ascending.end());
    cases.push_back({ "already sorted", ascending });
    std::reverse(ascending.begin(), ascending.end());
    cases.push_back({ "reverse sorted", ascending });
    cases.push_back({ "many duplicates", randomKeys(8195, 26, 0x1Fu) });
    cases.push_back({ "large full range", randomKeys(65539, 27) });
    return cases;
}

// Diagnostic check: stop at the first incorrect value and identify its stage.
template<class T>
bool compare(const std::vector<T>& actual, const std::vector<T>& expected,
    const std::string& stage) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cout << "    FAIL " << stage << " at index " << i
                << ": expected " << expected[i] << ", got " << actual[i] << '\n';
            return false;
        }
    }
    return true;
}

template<int RADIX_BITS, int ITEMS_PER_THREAD, int EXERCISE>
bool testRadix(const TestCase& tc) {
    static_assert(KEY_BITS % RADIX_BITS == 0, "Use a radix width dividing 32");
    constexpr int NUM_BUCKETS = 1 << RADIX_BITS;
    constexpr int TILE_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;
    constexpr Key MASK = NUM_BUCKETS - 1;
    const int N = static_cast<int>(tc.keys.size());
    if (N == 0) return true; // no launches for an empty input
    const int numBlocks = ceilDiv(N, TILE_SIZE);
    const int numEntries = NUM_BUCKETS * numBlocks;

    DeviceBuffer<Key> buf0(N), buf1(N);
    DeviceBuffer<unsigned int> counts(numEntries), offsets(numEntries);
    Key* src = buf0.get();
    Key* dst = buf1.get();
    CUDA_CHECK(cudaMemcpy(src, tc.keys.data(), N * sizeof(Key), cudaMemcpyHostToDevice));

    // Allocate CUB scan storage once, then reuse it across radix passes.
    size_t scanBytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes,
        counts.get(), offsets.get(), numEntries));
    DeviceBuffer<unsigned char> scanStorage(scanBytes);
    std::vector<Key> expected = tc.keys, actual(N);
    std::vector<unsigned int> cpuCounts(numEntries), gpuCounts(numEntries);

    for (int bitOffset = 0; bitOffset < KEY_BITS; bitOffset += RADIX_BITS) {
        CUDA_CHECK(cudaMemset(counts.get(), 0, numEntries * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(dst, 0xCD, N * sizeof(Key))); // detect unwritten keys

        // Stage 1: count each block's local buckets.
        radixCountKernel<RADIX_BITS, ITEMS_PER_THREAD> << <numBlocks, BLOCK_SIZE >> > (
            src, counts.get(), N, bitOffset, numBlocks);
        CUDA_CHECK(cudaGetLastError());

        // Validate the flattened count table against a CPU reference.
        std::fill(cpuCounts.begin(), cpuCounts.end(), 0u);
        for (int i = 0; i < N; ++i) {
            const int digit = (expected[i] >> bitOffset) & MASK;
            ++cpuCounts[digit * numBlocks + i / TILE_SIZE];
        }
        CUDA_CHECK(cudaMemcpy(gpuCounts.data(), counts.get(),
            numEntries * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        if (!compare(gpuCounts, cpuCounts, "counts, bit " + std::to_string(bitOffset)))
            return false;

        // Stage 2: scan the ENTIRE flattened table (not each row independently).
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scanStorage.get(), scanBytes,
            counts.get(), offsets.get(), numEntries));

        // Stage 3: stable local sorting and cooperative scatter.
        if constexpr (EXERCISE == 1) {
            radixScatterE1 << <numBlocks, BLOCK_SIZE >> > (src, dst, counts.get(), offsets.get(),
                N, bitOffset, numBlocks);
        }
        else if constexpr (EXERCISE == 2) {
            radixScatterE2<RADIX_BITS> << <numBlocks, BLOCK_SIZE >> > (src, dst, counts.get(), offsets.get(),
                N, bitOffset, numBlocks);
        }
        else {
            radixScatterE3<RADIX_BITS, ITEMS_PER_THREAD> << <numBlocks, BLOCK_SIZE >> > (
                src, dst, counts.get(), offsets.get(), N, bitOffset, numBlocks);
        }
        CUDA_CHECK(cudaGetLastError());

        // Checking every digit pass detects instability, which a final sorted
        // output check alone does not diagnose as clearly.
        std::stable_sort(expected.begin(), expected.end(), [bitOffset, MASK](Key a, Key b) {
            return ((a >> bitOffset) & MASK) < ((b >> bitOffset) & MASK);
            });
        CUDA_CHECK(cudaMemcpy(actual.data(), dst, N * sizeof(Key), cudaMemcpyDeviceToHost));
        if (!compare(actual, expected, "scatter, bit " + std::to_string(bitOffset)))
            return false;
        std::swap(src, dst);
    }
    auto fullySorted = tc.keys;
    std::sort(fullySorted.begin(), fullySorted.end());
    return compare(actual, fullySorted, "final radix sort");
}

bool testMerge(const TestCase& tc) {
    const int N = static_cast<int>(tc.keys.size());
    if (N < 2) return true; // trivial sorted input; no merge launches
    DeviceBuffer<Key> buf0(N), buf1(N);
    Key* src = buf0.get();
    Key* dst = buf1.get();
    CUDA_CHECK(cudaMemcpy(src, tc.keys.data(), N * sizeof(Key), cudaMemcpyHostToDevice));
    std::vector<Key> expected = tc.keys, actual(N);

    for (int runWidth = 1; runWidth < N; runWidth *= 2) {
        const int numPairs = ceilDiv(N, 2 * runWidth);
        const int blocksPerPair = ceilDiv(2 * runWidth, E4_TILE);
        const int numBlocks = numPairs * blocksPerPair;
        CUDA_CHECK(cudaMemset(dst, 0xCD, N * sizeof(Key)));
        mergePassE4 << <numBlocks, BLOCK_SIZE >> > (src, dst, N, runWidth, blocksPerPair);
        CUDA_CHECK(cudaGetLastError());

        // CPU reference for this bottom-up merge level.
        for (int start = 0; start < N; start += 2 * runWidth) {
            const int middle = std::min(start + runWidth, N);
            const int end = std::min(start + 2 * runWidth, N);
            std::inplace_merge(expected.begin() + start, expected.begin() + middle,
                expected.begin() + end);
        }
        CUDA_CHECK(cudaMemcpy(actual.data(), dst, N * sizeof(Key), cudaMemcpyDeviceToHost));
        if (!compare(actual, expected, "merge pass, runWidth " + std::to_string(runWidth)))
            return false;
        std::swap(src, dst);
    }
    auto fullySorted = tc.keys;
    std::sort(fullySorted.begin(), fullySorted.end());
    return compare(actual, fullySorted, "final merge sort");
}

template<class TestFn>
bool runSuite(const char* name, const std::vector<TestCase>& cases, TestFn test) {
    std::cout << "\n=== " << name << " ===\n";
    int passed = 0;
    for (const auto& tc : cases) {
        std::cout << "  " << tc.name << " (N=" << tc.keys.size() << ")\n";
        if (test(tc)) { ++passed; std::cout << "    PASS\n"; }
    }
    std::cout << "  " << passed << '/' << cases.size() << " tests passed\n";
    return passed == static_cast<int>(cases.size());
}

int main(int argc, char** argv) {
    const std::string selection = argc > 1 ? argv[1] : "all";
    if (selection != "all" && selection != "1" && selection != "2" &&
        selection != "3" && selection != "4") {
        std::cerr << "Usage: " << argv[0] << " [1|2|3|4|all]\n";
        return EXIT_FAILURE;
    }
    const auto cases = makeTests();
    bool ok = true;
    if (selection == "1" || selection == "all")
        ok = runSuite("Exercise 1: shared-memory 1-bit radix", cases,
            testRadix<1, 1, 1>) && ok;
    if (selection == "2" || selection == "all") {
        ok = runSuite("Exercise 2: 2-bit radix", cases, testRadix<2, 1, 2>) && ok;
        ok = runSuite("Exercise 2: 4-bit radix", cases, testRadix<4, 1, 2>) && ok;
    }
    if (selection == "3" || selection == "all")
        ok = runSuite("Exercise 3: coarsened 2-bit radix", cases,
            testRadix<2, E3_ITEMS_PER_THREAD, 3>) && ok;
    if (selection == "4" || selection == "all")
        ok = runSuite("Exercise 4: parallel merge sort", cases, testMerge) && ok;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << (ok ? "\nALL SELECTED TESTS PASSED\n" : "\nSOME TESTS FAILED (expected in starter code)\n");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
