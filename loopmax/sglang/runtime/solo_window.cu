// The single-request window as one CUDA graph: the captured draft + shallow-verification block
// runs in conditional WHILE bodies, and a one-thread kernel decides after every block whether the
// next block is drafted. A tentative prefix crosses the drafter's split boundary at most once per
// window, so the block graph for short prefixes loops first and the one for split prefixes second.
#include <cuda_runtime.h>

struct WindowBuffers {
    int *state;        // Field values, read by the host once per window
    const int *gate;   // shallow verdict on the last block: matched drafts, next anchor, stop flag
    long long *ids;    // anchor of the next block
    int *visible;      // prefix the next block reads
    int *offset;       // row of the window at which the next block starts
    int limit;         // KV slots the request owns
    int split;         // prefix length from which the drafter reads its prefix in parts
    int minimum;       // matched drafts a block needs before another block follows it
};

enum Field { Remaining, Base, Blocks, Width, Correction, Tail, Fields };

__global__ void initialize(int *state, int prefix, int remaining) {
    int i = threadIdx.x;
    if (i < Fields)
        state[i] = i == Remaining ? remaining : i == Base ? prefix : 0;
}

__global__ void decide(WindowBuffers b, cudaGraphConditionalHandle short_loop,
                       cudaGraphConditionalHandle split_loop) {
    constexpr int block = 16;
    int *s = b.state;
    int offset = *b.offset, base = s[Base], remaining = s[Remaining];
    int matched = b.gate[0], correction = b.gate[1], stop = b.gate[2];
    ++s[Blocks];
    s[Width] = offset + block;
    // The next block starts after the agreed prefix: its anchor is the shallow stage's own token.
    int keep = offset + 1 + matched;
    bool extend = offset + block < remaining && !stop && matched >= b.minimum &&
                  base + keep + block <= b.limit;
    bool full = extend && remaining - keep >= block;
    if (extend) {
        *b.ids = correction;
        *b.visible = base + keep;
        *b.offset = keep;
        if (!full) {
            // Fewer than sixteen rows are left: the host drafts the short last block.
            s[Width] = remaining;
            s[Tail] = remaining - keep;
            s[Correction] = correction;
        }
    }
    bool split = base + keep >= b.split;
    cudaGraphSetConditional(short_loop, full && !split);
    cudaGraphSetConditional(split_loop, full && split);
}

static cudaError_t add_decision(cudaGraph_t graph, cudaGraphNode_t dep, cudaGraphNode_t *node,
                                WindowBuffers b, cudaGraphConditionalHandle short_loop,
                                cudaGraphConditionalHandle split_loop) {
    void *args[] = {&b, &short_loop, &split_loop};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(decide);
    params.kernelParams = args;
    params.gridDim = params.blockDim = dim3(1);
    return cudaGraphAddKernelNode(node, graph, dep ? &dep : nullptr, dep ? 1 : 0, &params);
}

static cudaError_t add_loop(cudaGraph_t graph, cudaGraphNode_t dep, cudaGraphNode_t *node,
                            cudaGraph_t captured, cudaGraphConditionalHandle own, WindowBuffers b,
                            cudaGraphConditionalHandle short_loop, cudaGraphConditionalHandle split_loop,
                            const char **stage) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = own;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    *stage = "add conditional WHILE";
#if CUDART_VERSION >= 13000
    auto error = cudaGraphAddNode(node, graph, &dep, nullptr, 1, &params);
#else
    auto error = cudaGraphAddNode(node, graph, &dep, 1, &params);
#endif
    if (error != cudaSuccess) return error;
    cudaGraph_t body = params.conditional.phGraph_out[0];
    cudaGraphNode_t block, update;
    *stage = "embed the captured block in WHILE";
    error = cudaGraphAddChildGraphNode(&block, body, nullptr, 0, captured);
    if (error != cudaSuccess) return error;
    *stage = "add the decision to WHILE";
    return add_decision(body, block, &update, b, short_loop, split_loop);
}

extern "C" int window_create(cudaGraph_t short_block, cudaGraph_t split_block, WindowBuffers b,
                             cudaGraphExec_t *out, const char **stage) {
    cudaGraph_t graph{};
    *stage = "create window graph";
    auto error = cudaGraphCreate(&graph, 0);
    if (error != cudaSuccess) return error;
    cudaGraphConditionalHandle short_loop{}, split_loop{};
    cudaGraphNode_t initial{}, low{}, high{};
    *stage = "create conditional handles";
    error = cudaGraphConditionalHandleCreate(&short_loop, graph, 0, 0);
    if (error == cudaSuccess)
        error = cudaGraphConditionalHandleCreate(&split_loop, graph, 0, 0);
    if (error == cudaSuccess) {
        // The host has already run the first block; this decision is about the second.
        *stage = "add first decision";
        error = add_decision(graph, nullptr, &initial, b, short_loop, split_loop);
    }
    if (error == cudaSuccess)
        error = add_loop(graph, initial, &low, short_block, short_loop, b, short_loop, split_loop, stage);
    if (error == cudaSuccess)
        error = add_loop(graph, low, &high, split_block, split_loop, b, short_loop, split_loop, stage);
    if (error == cudaSuccess) {
        *stage = "instantiate window graph";
        error = cudaGraphInstantiateWithFlags(out, graph, 0);
    }
    cudaGraphDestroy(graph);
    return error;
}

extern "C" int window_launch(cudaGraphExec_t exec, cudaStream_t stream,
                             int *state, int prefix, int remaining) {
    initialize<<<1, 32, 0, stream>>>(state, prefix, remaining);
    auto error = cudaGetLastError();
    return error == cudaSuccess ? cudaGraphLaunch(exec, stream) : error;
}

extern "C" const char *window_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

extern "C" void window_destroy(cudaGraphExec_t exec) {
    cudaGraphExecDestroy(exec);
}
