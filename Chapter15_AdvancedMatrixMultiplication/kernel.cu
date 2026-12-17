// PMPP Chapter 15 exercises 1-3 — original practice scaffold based on Figs. 15.2-15.10.
// nvcc -std=c++17 -O3 -arch=sm_86 pmpp_ch15_exercises.cu -o pmpp_ch15
// ./pmpp_ch15 baseline | ex1 | ex2 | ex12 | ex3
// ex1/ex2 begin with scalar fallbacks. ex3 intentionally fails until TODOs are filled.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

constexpr int bM = 128, bN = 128, bK = 8;
constexpr int tM = 8, tN = 8;
constexpr int NUM_THREADS_PER_BLOCK = 256;
constexpr int WARP_SIZE = 32;
static_assert((bM / tM)* (bN / tN) == NUM_THREADS_PER_BLOCK, "Tile mismatch");

#define CUDA_CHECK(call) do { cudaError_t err = (call); \
    if (err != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s\n", \
    __FILE__, __LINE__, cudaGetErrorString(err)); std::exit(EXIT_FAILURE); } \
} while (0)

__device__ __forceinline__ bool aligned16(const void* p) {
	return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

// Fig. 15.5: scalar global -> shared load. lda/ldas are strides in floats.
// H/W are logical tile dimensions, maxRow/maxCol are remaining valid extents.
template<int H, int W>
__device__ __forceinline__ void loadTileScalar(
	const float* T, int lda, int maxRow, int maxCol, float* T_s, int ldas) {
	static_assert(NUM_THREADS_PER_BLOCK % W == 0, "Use whole rows");
	constexpr int rowsPerSubTile = NUM_THREADS_PER_BLOCK / W;
	constexpr int numSubTiles = (H + rowsPerSubTile - 1) / rowsPerSubTile;
#pragma unroll
	for (int s = 0; s < numSubTiles; ++s) {
		int row = s * rowsPerSubTile + threadIdx.x / W;
		int col = threadIdx.x % W;
		if (row < H) {
			T_s[row * ldas + col] = (row < maxRow && col < maxCol)
				? T[row * lda + col] : 0.0f;
		}
	}
}

// EXERCISE 1 — replace the scalar fallback with float4 loads.
// Map threads to four-float chunks, not individual floats.
// Preserve zero fill for out-of-bounds elements; support unaligned rows.
// Hint: even with a cudaMalloc-aligned allocation, a row start may be unaligned.
// Check both pointers if you choose a float4 shared-memory store too.
template<int H, int W>
__device__ __forceinline__ void loadTileVector(
	const float* T, int lda, int maxRow, int maxCol, float* T_s, int ldas) {
	static_assert(W % 4 == 0, "Vector chunks must fit the logical rowIter");
	// TODO 1a: determine vector chunks per row and per tile.
	// TODO 1b: assign chunks to threads and iterate over remaining chunks.
	// TODO 1c: for fully valid aligned chunks, load one float4 from global.
	// TODO 1d: unpack into shared memory (or aligned vector store).
	// TODO 1e: handle partial/unaligned chunks with guarded scalar accesses.

	// How many vector chunks per row and per tile?
	// Per row: W / 4 chunks, Per tile: (W / 4) * H chunks
	constexpr int chunksPerRow = W / 4;
	constexpr int chunksPerTile = H * chunksPerRow;

	// A subtile <- What each thread loads within a tile
	constexpr int numSubtiles = (chunksPerTile + NUM_THREADS_PER_BLOCK - 1) / NUM_THREADS_PER_BLOCK;
	for (int subtileIdx = 0; subtileIdx < numSubtiles; subtileIdx++)
		/*
		* Another simpler alternative: Block-stride indexing
		* for (int chunkIdx1D = threadIdx.x; ; chunkIdx1D < chunksPerTile; chunkIdx1D += blockDim.x)
		*/
	{
		// Assign chunk 1D idx to each thread
		int chunkIdx1D = subtileIdx * NUM_THREADS_PER_BLOCK + threadIdx.x;
		if (chunkIdx1D >= chunksPerTile)
			break;

		// Now we use the chunk Idx 1D to find the row and col to load from
		int row = chunkIdx1D / chunksPerRow;
		int col = (chunkIdx1D % chunksPerRow) * 4;
		float* dst = T_s + row * ldas + col;
		if (row < maxRow && (col + 3) < maxCol)
		{
			// Need to construct the ptr chunkStart AFTER the check above, otherwise it might be C++ UB if it's an area outside valid memory range
			const float* chunkStart = T + (row * lda + col);
			if (aligned16(chunkStart))
			{
				float4 val = *reinterpret_cast<const float4*>(chunkStart);
				if (aligned16(dst))
				{
					*reinterpret_cast<float4*>(dst) = val;
				}
				else
				{
					dst[0] = val.x;
					dst[1] = val.y;
					dst[2] = val.z;
					dst[3] = val.w;
				}
				continue;
			}
		}

		// Scalar fallback
#pragma unroll
		for (int i = 0; i < 4; i++)
		{
			dst[i] = (row < maxRow && col + i < maxCol) ? T[row * lda + col + i] : 0.0f;
		}
	} // subtile for loop iteration
}

// Fig. 15.4: output accumulators start at zero.
template<int R, int C>
__device__ __forceinline__ void clear(float(&out)[R][C]) {
#pragma unroll
	for (int r = 0; r < R; ++r) {
#pragma unroll
		for (int c = 0; c < C; ++c)
		{
			out[r][c] = 0.0f;
		}
	}
}

// Fig. 15.9: register-tiled input strips; one outer product per k.
__device__ __forceinline__ void mm(const float* a, int lda,
	const float* b, int ldb,
	float(&c)[tM][tN]) {
#pragma unroll
	for (int k = 0; k < bK; ++k) {
		float a_r[tM], b_r[tN];
#pragma unroll
		for (int r = 0; r < tM; ++r)
		{
			a_r[r] = a[r * lda + k];
		}
#pragma unroll
		for (int col = 0; col < tN; ++col)
		{
			b_r[col] = b[k * ldb + col];
		}
#pragma unroll
		for (int r = 0; r < tM; ++r) {
#pragma unroll
			for (int col = 0; col < tN; ++col) {
				c[r][col] += a_r[r] * b_r[col];
			}
		}
	}
}

// Fig. 15.7: register -> global store. Base pointer must be valid.
template<int R, int C>
__device__ __forceinline__ void writeTileScalar(
	float* dst, int ldc, int maxRow, int maxCol, const float(&c)[R][C]) {
#pragma unroll
	for (int r = 0; r < R; ++r) {
#pragma unroll
		for (int col = 0; col < C; ++col) {
			if (r < maxRow && col < maxCol)
			{
				dst[r * ldc + col] = c[r][col];
			}
		}
	}
}

// EXERCISE 2 — replace scalar fallback with float4 stores.
// Works for both an 8x8 tile and the 4x4 physical subtiles of Exercise 3.
template<int R, int C>
__device__ __forceinline__ void writeTileVector(
	float* dst, int ldc, int maxRow, int maxCol, const float(&c)[R][C]) {
	static_assert(C % 4 == 0, "Vector store requires whole logical chunks");
	// TODO 2a: keep row/chunk loops at compile-time bounds; unroll them.
	// TODO 2b: construct float4 from four output accumulators.
	// TODO 2c: store it when all four outputs are valid and address is aligned.
	// TODO 2d: otherwise store only the valid elements individually.

	// This is called for a SINGLE thread. Writing a subtile within a tile
#pragma unroll
	for (int r = 0; r < R; r++)
	{
#pragma unroll
		for (int rowChunkIdx = 0; 4 * rowChunkIdx < C; rowChunkIdx++)
		{
			int col = 4 * rowChunkIdx;
			if (r < maxRow && col + 3 < maxCol)
			{
				float* dstAddress = dst + r * ldc + col;
				if (aligned16(dstAddress))
				{
					// Do the vector store

					// WRONG -> We didn't check the source's alignment, and we don't need to, we want a vectorized store instead of vectorized load
					// Also, since trying to retrieve an address on c[r][col] may cause the accumulated result (c) get stored in local memory, instead of registers
					//*reinterpret_cast<float4*>(dstAddress) = *reinterpret_cast<const float4*>(&c[r][col]);

					float4 val = make_float4(c[r][col], c[r][col + 1], c[r][col + 2], c[r][col + 3]);
					*reinterpret_cast<float4*>(dstAddress) = val;
					continue;
				}
			}
			// Fall back to default scalar store
#pragma unroll
			for (int i = 0; i < 4; i++)
			{
				if (r < maxRow && col + i < maxCol)
				{
					dst[r * ldc + col + i] = c[r][col + i];
				}
			}
		}
	}
}

// Fig. 15.3: baseline block tile; input load and output store selectable.
template<bool VectorLoad, bool VectorStore>
__global__ void mm_tiled_kernel(const float* A, const float* B, float* C,
	int M, int N, int K) {
	const int bRow = blockIdx.y * bM, bCol = blockIdx.x * bN;
	constexpr int tilesPerBlockX = bN / tN;
	const int ty = threadIdx.x / tilesPerBlockX;
	const int tx = threadIdx.x % tilesPerBlockX;
	const int tRow = ty * tM, tCol = tx * tN;
	float C_r[tM][tN];
	clear(C_r);
	__shared__ __align__(16) float A_s[bM][bK];
	__shared__ __align__(16) float B_s[bK][bN];
	for (int tile = 0; tile < (K + bK - 1) / bK; ++tile) {
		const int k0 = tile * bK;
		if constexpr (VectorLoad) {
			loadTileVector<bM, bK>(&A[bRow * K + k0], K, M - bRow, K - k0, &A_s[0][0], bK);
			loadTileVector<bK, bN>(&B[k0 * N + bCol], N, K - k0, N - bCol, &B_s[0][0], bN);
		}
		else {
			loadTileScalar<bM, bK>(&A[bRow * K + k0], K, M - bRow, K - k0, &A_s[0][0], bK);
			loadTileScalar<bK, bN>(&B[k0 * N + bCol], N, K - k0, N - bCol, &B_s[0][0], bN);
		}
		__syncthreads();
		mm(&A_s[tRow][0], bK, &B_s[0][tCol], bN, C_r);
		__syncthreads();
	}
	const int row = bRow + tRow, col = bCol + tCol;
	if (row < M && col < N) {
		float* dst = &C[row * N + col];
		if constexpr (VectorStore)
		{
			writeTileVector(dst, N, M - row, N - col, C_r);
		}
		else
		{
			writeTileScalar(dst, N, M - row, N - col, C_r);
		}
	}
}

// EXERCISE 3 — Fig. 15.10: 8 warps in a 2x4 arrangement;
// each warp has 32 lanes arranged in 8x4, owns a 64x32 output tile,
// and each lane owns four 4x4 physical subtiles (64 outputs total).
constexpr int WARPS_Y = 2, WARPS_X = 4;
constexpr int wM = bM / WARPS_Y, wN = bN / WARPS_X;
constexpr int LANES_Y = 8, LANES_X = 4;
constexpr int sM = 4, sN = 4; // Dimension of each subtile (Each thread owns four separate 4x4 subtiles, one in each quadrant of its warp tile)
constexpr int qM = wM / 2, qN = wN / 2; // Each quadrant dimension
static_assert(WARPS_Y * WARPS_X * WARP_SIZE == NUM_THREADS_PER_BLOCK, "Warp layout");
static_assert(LANES_Y * LANES_X == WARP_SIZE, "Lane layout");
static_assert(LANES_Y * sM == qM && LANES_X * sN == qN, "Quadrant layout");

struct ThreadTile {
	int row[2]; // block-relative row base in top and bottom quadrants (The top left of the 4x4 subtile!!)
	int col[2]; // block-relative col base in left and right quadrants
};

__device__ __forceinline__ ThreadTile mapThreadToSubTiles() {
	int warpId = threadIdx.x / WARP_SIZE;
	int laneId = threadIdx.x % WARP_SIZE;
	// TODO 3a: map warpId to (warpY,warpX), laneId to (laneY,laneX).
	int warpX = warpId % WARPS_X;
	int warpY = warpId / WARPS_X;

	int laneX = laneId % LANES_X;
	int laneY = laneId / LANES_X;

	// TODO 3b: calculate the warp origin and the two row/col bases.
	int blockLocalRow0 = warpY * wM + laneY * sM;
	int blockLocalRow1 = blockLocalRow0 + qM;

	int blockLocalCol0 = warpX * wN + laneX * sN;
	int blockLocalCol1 = blockLocalCol0 + qN;

	// Each combination of a row base and col base identifies one 4x4 tile.
	return { {blockLocalRow0, blockLocalRow1}, {blockLocalCol0, blockLocalCol1} };
}

// Retain the 8-element logical A/B strips by concatenating two 4-element strips.
// Keep output indexed as [quadrantY][quadrantX][localRow][localCol].
__device__ __forceinline__ void mmWarp(
	const float* A_s, int lda, const float* B_s, int ldb,
	const ThreadTile& t, float(&C_r)[2][2][sM][sN]) {
#pragma unroll
	for (int k = 0; k < bK; ++k) {
		float a_r[2][sM], b_r[2][sN];
		// TODO 3c: load two A strips from the two row bases into a_r.
#pragma unroll
		for (unsigned int rowIter = 0; rowIter < sM; rowIter++)
		{
			a_r[0][rowIter] = A_s[(t.row[0] + rowIter) * lda + k];
			a_r[1][rowIter] = A_s[(t.row[1] + rowIter) * lda + k];
		}
		// TODO 3d: load two B strips from the two col bases into b_r.
#pragma unroll
		for (unsigned int colIter = 0; colIter < sN; colIter++)
		{
			b_r[0][colIter] = B_s[k * ldb + (t.col[0] + colIter)];
			b_r[1][colIter] = B_s[k * ldb + (t.col[1] + colIter)];
		}
		// TODO 3e: use all four combinations of strips to update C_r.
		// Unroll fixed-size loops so the arrays can be placed in registers.
#pragma unroll
		for (unsigned int rowIter = 0; rowIter < sM; rowIter++)
		{
#pragma unroll
			for (unsigned int colIter = 0; colIter < sN; colIter++)
			{
				C_r[0][0][rowIter][colIter] += a_r[0][rowIter] * b_r[0][colIter];
				C_r[0][1][rowIter][colIter] += a_r[0][rowIter] * b_r[1][colIter];
				C_r[1][0][rowIter][colIter] += a_r[1][rowIter] * b_r[0][colIter];
				C_r[1][1][rowIter][colIter] += a_r[1][rowIter] * b_r[1][colIter];
			}
		}
	}
}

__device__ __forceinline__ void writeWarpTile(
	float* C, int M, int N, int bRow, int bCol,
	const ThreadTile& t, const float(&C_r)[2][2][sM][sN]) {
	// TODO 3f: iterate over all four subtiles (unrolled).
	// TODO 3g: compute global row/col origin; check origin is in bounds.
	// TODO 3h: call writeTileVector for that 4x4 subtile and remaining extents.
#pragma unroll
	for (int i = 0; i < 2; i++)
	{
#pragma unroll
		for (int j = 0; j < 2; j++)
		{
			int globalRow = bRow + t.row[i];
			int globalCol = bCol + t.col[j];
			if (globalRow < M && globalCol < N)
			{
				writeTileVector(C + globalRow * N + globalCol, N, M - globalRow, N - globalCol, C_r[i][j]);
			}
		}
	}
}

__global__ void mm_warp_kernel(const float* A, const float* B, float* C,
	int M, int N, int K) {
	int bRow = blockIdx.y * bM, bCol = blockIdx.x * bN;
	ThreadTile t = mapThreadToSubTiles();
	float C_r[2][2][sM][sN];
#pragma unroll
	for (int qy = 0; qy < 2; ++qy) {
#pragma unroll
		for (int qx = 0; qx < 2; ++qx) clear(C_r[qy][qx]);
	}
	constexpr int lda_s = bK + 4; // The padded version!!! When I profiled A_s had a lot of shared memory bank conflict
	__shared__ __align__(16) float A_s[bM][lda_s];
	__shared__ __align__(16) float B_s[bK][bN];
	for (int tile = 0; tile < (K + bK - 1) / bK; ++tile) {
		int k0 = tile * bK;
		loadTileVector<bM, bK>(&A[bRow * K + k0], K, M - bRow, K - k0, &A_s[0][0], lda_s);
		loadTileVector<bK, bN>(&B[k0 * N + bCol], N, K - k0, N - bCol, &B_s[0][0], bN);
		__syncthreads();
		mmWarp(&A_s[0][0], lda_s, &B_s[0][0], bN, t, C_r);
		__syncthreads();
	}
	writeWarpTile(C, M, N, bRow, bCol, t, C_r);
}

// ---------------- Host-side test / timing harness (provided) ----------------
enum class Mode { Baseline, Ex1, Ex2, Ex12, Ex3 };
void launch(Mode mode, const float* A, const float* B, float* C, int M, int N, int K) {
	dim3 grid((N + bN - 1) / bN, (M + bM - 1) / bM);
	switch (mode) {
	case Mode::Baseline: mm_tiled_kernel<false, false> << <grid, NUM_THREADS_PER_BLOCK >> > (A, B, C, M, N, K); break;
	case Mode::Ex1: mm_tiled_kernel<true, false> << <grid, NUM_THREADS_PER_BLOCK >> > (A, B, C, M, N, K); break;
	case Mode::Ex2: mm_tiled_kernel<false, true> << <grid, NUM_THREADS_PER_BLOCK >> > (A, B, C, M, N, K); break;
	case Mode::Ex12: mm_tiled_kernel<true, true> << <grid, NUM_THREADS_PER_BLOCK >> > (A, B, C, M, N, K); break;
	case Mode::Ex3: mm_warp_kernel << <grid, NUM_THREADS_PER_BLOCK >> > (A, B, C, M, N, K); break;
	}
	CUDA_CHECK(cudaGetLastError());
}

bool test(Mode mode, int M, int N, int K, bool profile = false) {
	std::vector<float> A(M * K), B(K * N), C(M * N), ref(M * N);

	// Deterministic signed nonzero-pattern data (binary fractions).
	for (size_t i = 0; i < A.size(); ++i) {
		A[i] = float(int((i * 17 + 3) % 31) - 15) / 16;
	}
	for (size_t i = 0; i < B.size(); ++i) {
		B[i] = float(int((i * 13 + 7) % 29) - 14) / 16;
	}

	if (!profile)
	{
		for (int r = 0; r < M; ++r) {
			for (int c = 0; c < N; ++c) {
				float v = 0;
				for (int k = 0; k < K; ++k)
				{
					v += A[r * K + k] * B[k * N + c];
				}
				ref[r * N + c] = v;
			}
		}
	}

	float* dA = nullptr, * dB = nullptr, * dC = nullptr;
	CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&dC, C.size() * sizeof(float)));
	CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(dC, 0xff, C.size() * sizeof(float))); // NaN sentinel for unwritten outputs
	launch(mode, dA, dB, dC, M, N, K);
	CUDA_CHECK(cudaDeviceSynchronize());

	int errors = 0;
	if (!profile)
	{
		CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
		for (size_t i = 0; i < C.size(); ++i) {
			if (!std::isfinite(C[i]) || std::abs(C[i] - ref[i]) > 1e-4f * (1 + std::abs(ref[i]))) {
				if (errors < 3) std::printf("  mismatch (%zu,%zu): GPU=%g CPU=%g\n", i / N, i % N, C[i], ref[i]);
				++errors;
			}
		}
	}

	if (!profile)
	{
		std::printf("M=%d N=%d K=%d: %s (%d errors)\n", M, N, K, errors ? "FAIL" : "PASS", errors);
		if (!errors) {
			cudaEvent_t start, stop;
			CUDA_CHECK(cudaEventCreate(&start));
			CUDA_CHECK(cudaEventCreate(&stop));
			constexpr int repetitions = 20;
			CUDA_CHECK(cudaEventRecord(start));
			for (int i = 0; i < repetitions; ++i)
				launch(mode, dA, dB, dC, M, N, K);
			CUDA_CHECK(cudaEventRecord(stop));
			CUDA_CHECK(cudaEventSynchronize(stop));
			float ms = 0;
			CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
			std::printf("  Average kernel time: %.4f ms (Not a throughput benchmark)\n", ms / repetitions);
			CUDA_CHECK(cudaEventDestroy(start));
			CUDA_CHECK(cudaEventDestroy(stop));
		}
	}
	CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
	return errors == 0;
}

int main(int argc, char** argv) {
	const char* name = argc > 1 ? argv[1] : "baseline";
	Mode mode;
	if (!std::strcmp(name, "baseline")) mode = Mode::Baseline;
	else if (!std::strcmp(name, "ex1")) mode = Mode::Ex1;
	else if (!std::strcmp(name, "ex2")) mode = Mode::Ex2;
	else if (!std::strcmp(name, "ex12")) mode = Mode::Ex12;
	else if (!std::strcmp(name, "ex3")) mode = Mode::Ex3;
	else { std::fprintf(stderr, "Usage: %s [baseline|ex1|ex2|ex12|ex3]\n", argv[0]); return 1; }
	bool ok = true;
	/*
	ok = test(mode, 128, 128, 8) && ok;       // exactly one block and one K tile
	ok = test(mode, 256, 256, 256) && ok;     // aligned, multiple blocks and K tiles
	ok = test(mode, 259, 253, 19) && ok;      // ragged tiles and unaligned row strides
	ok = test(mode, 3, 5, 1) && ok;          // tiny input; partial vectors and tiles
	*/
	ok = test(mode, 4096, 4096, 4096, true) && ok; // For profiling
	return ok ? 0 : 1;
}
