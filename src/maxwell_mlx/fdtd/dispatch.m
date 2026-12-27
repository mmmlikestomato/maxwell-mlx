// Private bridge for reuse.py. Each active invocation owns its leased buffers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include <stdatomic.h>

@interface TileContext : NSObject {
@public
    id<MTLBuffer> spare[2][7], staging[10];
    BOOL paired, inflight, direct;
    id<MTLSharedEvent> fence;
    id<MTLCommandBuffer> finalCommand;
    uint64_t generation;
    dispatch_semaphore_t event;
    atomic_bool finished;
    atomic_int pending;
    double submitted, notified, ended, started, signaled;
    int failure, last;
    double metrics[9];
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernel;
}
@end
@implementation TileContext
@end

void *make_tile(const char *source) {
    @autoreleasepool {
        TileContext *c = [TileContext new];
        c->paired = strstr(source,"#define PAIR_CELLS") != NULL;
        c->device = MTLCreateSystemDefaultDevice();
        c->queue = [c->device newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opt.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [c->device newLibraryWithSource:@(source) options:opt error:&err];
        if (lib) {
            id<MTLFunction> fn = [lib newFunctionWithName:@"step"];
            if (fn) c->kernel = [c->device newComputePipelineStateWithFunction:fn error:&err];
        }
        if (!c->queue || !c->kernel || c->kernel.maxTotalThreadsPerThreadgroup < (c->paired?512:1024) ||
            (strstr(source, "#define RESIDENT_SIMD") && c->kernel.threadExecutionWidth != 32)) {
            NSLog(@"Metal tile unavailable: %@", err);
            return NULL;
        }
        return (__bridge_retained void *)c;
    }
}

void drop_tile(void *ptr) {
    @autoreleasepool {
        TileContext *c = CFBridgingRelease(ptr);
        if (c->inflight) {
            if (c->direct) [c->finalCommand waitUntilCompleted];
            else dispatch_semaphore_wait(c->event, DISPATCH_TIME_FOREVER);
        }
    }
}

// A prepared solve has its own queue and buffers. Only the compiled kernel
// and device are shared. Never borrow another plan's material coefficients.
void *new_workspace(void *ptr) {
    @autoreleasepool {
        TileContext *base = (__bridge TileContext *)ptr;
        TileContext *c = [TileContext new];
        c->paired = base->paired;
        c->event = dispatch_semaphore_create(0);
        atomic_init(&c->finished, false);
        atomic_init(&c->pending,0);
        c->device = base->device;
        c->queue = [c->device newCommandQueue];
        c->kernel = base->kernel;
        if (!c->queue) return NULL;
        return (__bridge_retained void *)c;
    }
}

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }

// stats: submission, exposed wait, download, allocated bytes, command count,
// minimum and maximum dispatches per command, upload.
static void complete_part(TileContext *c) {
    if (atomic_fetch_sub(&c->pending,1)==1) {
        c->signaled = now();
        atomic_store(&c->finished,true);
        dispatch_semaphore_signal(c->event);
    }
}

static int dispatch_tiles(int mode, void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    @autoreleasepool {
        TileContext *c = (__bridge TileContext *)ptr;
        id<MTLBuffer> state[2][7], args[10];
        double start = now();
        // Lease a complete pair. Concurrent callers allocate their own if busy.
        BOOL stream = mode != 0;
        BOOL asyncMode = mode == 5;
        BOOL prepared = mode == 3 || asyncMode || mode == 6;
        BOOL timed = mode >= 3;
        BOOL pool = prepared || (stream && x*y <= 65536);
        if (pool) @synchronized(c) {
            if (mode >= 2) for (int k=0; k<10; ++k) {
                args[k] = c->staging[k];
                c->staging[k] = nil;
            }
            for (int j=0; j<2; ++j) for (int k=0; k<7; ++k) {
                state[j][k] = c->spare[j][k];
                c->spare[j][k] = nil;
            }
        }
        for (int j=0; j<2; ++j) for (int k=0; k<7; ++k) {
            if (!state[j][k]) {
                state[j][k] = [c->device newBufferWithLength:sizes[k] options:MTLResourceStorageModeShared];
            } else if (j==0) {
                memset(state[j][k].contents,0,sizes[k]);
            }
            if (!state[j][k]) return 1;
            stats[3] += state[j][k].allocatedSize;
        }
        for (int k=0; k<10; ++k) {
            // The waveform length can change even when the compiled tile matches.
            if (args[k] && args[k].length == sizes[k+7]) {
                if (!prepared || k==9) memcpy(args[k].contents, inputs[k], sizes[k+7]);
            }
            else
                args[k] = [c->device newBufferWithBytes:inputs[k] length:sizes[k+7] options:MTLResourceStorageModeShared];
            if (!args[k]) return 1;
            stats[3] += args[k].allocatedSize;
        }
        stats[7] = now()-start;
        int span = 32-2*depth;
        MTLSize groups = MTLSizeMake((y+span-1)/span,(x+span-1)/span,1);
        int window = MIN(24, MAX(4, 6000000/(x*y)));
        if (stream) window = MIN(128, MAX(4, 12000000/(x*y)));
        stats[5] = blocks;
        id<MTLCommandBuffer> previous = nil;
        for (int i=0; i<blocks;) {
            @autoreleasepool {
                double t = now();
                id<MTLCommandBuffer> cmd = [c->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return 2;
                [enc setComputePipelineState:c->kernel];
                for (int k=0; k<10; ++k) [enc setBuffer:args[k] offset:0 atIndex:k+7];
                int count = MIN(blocks-i, window);
                stats[4]++;
                stats[5] = MIN(stats[5],count);
                stats[6] = MAX(stats[6],count);
                for (int end=i+count; i<end; ++i) {
                    for (int k=0; k<7; ++k) {
                        [enc setBuffer:state[i&1][k] offset:0 atIndex:k];
                        [enc setBuffer:state[1-(i&1)][k] offset:0 atIndex:k+17];
                    }
                    [enc setBufferOffset:i*depth*sizeof(float) atIndex:16];
                    [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(32,c->paired?16:32,1)];
                }
                [enc endEncoding];
                if (asyncMode && c->direct) {
                    // Single command only. The fence follows every field write.
                    c->finalCommand = cmd;
                    [cmd encodeSignalEvent:c->fence value:c->generation];
                } else if (asyncMode && i == blocks) {
                    [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        c->notified = now();
                        c->failure = done.status == MTLCommandBufferStatusCompleted ? 0 : 3;
                        c->started = done.GPUStartTime;
                        c->ended = done.GPUEndTime;
                        complete_part(c);
                    }];
                }
                if ((asyncMode || mode==6) && i==blocks) c->submitted = now();
                [cmd commit];
                stats[0] += now()-t;
                if (previous) {
                    t = now();
                    [previous waitUntilCompleted];
                    stats[1] += now()-t;
                    if (previous.error) {
                        [cmd waitUntilCompleted];
                        if (asyncMode && i==blocks) {
                            // waitUntilCompleted includes the handler.
                            c->failure = 3;
                            return 0;
                        }
                        return 3;
                    }
                    double duration = previous.GPUEndTime-previous.GPUStartTime;
                    if (timed) stats[8] += duration;
                    if (duration > .012) window = MAX(4,window/2);
                    else if (duration > 0 && duration < .003) window = MIN(128,window*2);
                }
                previous = cmd;
            }
        }
        if (asyncMode) {
            c->last = blocks&1;
            for (int j=0; j<2; ++j) for (int k=0; k<7; ++k)
                c->spare[j][k] = state[j][k];
            for (int k=0; k<10; ++k) c->staging[k] = args[k];
            return 0;
        }
        double t = now();
        [previous waitUntilCompleted];
        if (mode==6) {
            stats[9] = previous.GPUStartTime - c->submitted;
            stats[10] = now() - previous.GPUEndTime;
        }
        stats[1] += now()-t;
        if (previous.error) return 3;
        if (timed) stats[8] += previous.GPUEndTime-previous.GPUStartTime;
        t = now();
        for (int k=0; k<3; ++k) memcpy(outputs[k],state[blocks&1][k].contents,sizes[k]);
        stats[2] = now()-t;
        if (pool) @synchronized(c) {
            for (int j=0; j<2; ++j) for (int k=0; k<7; ++k)
                c->spare[j][k] = state[j][k];
            if (mode >= 2) for (int k=0; k<10; ++k)
                if (prepared || args[k].length <= 1024*1024) c->staging[k] = args[k];
        }
        return 0;
    }
}

int run_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(NO,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

int stream_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(YES,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

int resident_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(2,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

int prepared_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(3,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

int timed_resident_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
             const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(4,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

// One outstanding job per workspace. The Python owner holds the workspace,
// inputs and sizes alive until collect returns. No user output pointer is
// passed to a background thread.
int profile_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
                 const void **inputs, void **outputs, double *stats) {
    return dispatch_tiles(6,ptr,x,y,depth,blocks,sizes,inputs,outputs,stats);
}

int start_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
                const void **inputs) {
    @autoreleasepool {
        TileContext *c = (__bridge TileContext *)ptr;
        if (c->inflight) return 4;
        c->inflight = YES;
        c->direct = NO;
        memset(c->metrics,0,sizeof(c->metrics));
        atomic_store(&c->finished,false);
        atomic_store(&c->pending,2);
        void (^encode)(void) = ^{
            int err = dispatch_tiles(5,ptr,x,y,depth,blocks,sizes,inputs,NULL,c->metrics);
            if (err) {
                c->failure = err;
                complete_part(c);
            }
            complete_part(c);
        };
        // One command: submit directly. Long solves keep their bounded window
        // and encode subsequent commands away from the calling thread.
        if (blocks <= MIN(128, MAX(4,12000000/(x*y)))) encode();
        else dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),encode);
        return 0;
    }
}

// Short independent solves can consume results directly at the GPU fence.
// Multi-command jobs retain the callback path and check every command.
int start_fenced_tile(void *ptr, int x, int y, int depth, int blocks, const size_t *sizes,
                      const void **inputs) {
    @autoreleasepool {
        TileContext *c = (__bridge TileContext *)ptr;
        if (c->inflight) return 4;
        if (@available(macOS 12.0, *)) {
            if (blocks <= MIN(128, MAX(4,12000000/(x*y)))) {
                if (!c->fence) c->fence = [c->device newSharedEvent];
                if (c->fence) {
                    c->direct = YES;
                    c->generation++;
                    memset(c->metrics,0,sizeof(c->metrics));
                    int err=dispatch_tiles(5,ptr,x,y,depth,blocks,sizes,inputs,NULL,c->metrics);
                    c->inflight = err==0;
                    return err;
                }
            }
        }
        return start_tile(ptr,x,y,depth,blocks,sizes,inputs);
    }
}

int tile_done(void *ptr) {
    TileContext *c = (__bridge TileContext *)ptr;
    if (c->direct)
        return c->fence.signaledValue >= c->generation || c->finalCommand.status == MTLCommandBufferStatusError;
    return atomic_load(&c->finished);
}

int collect_tile(void *ptr, void **outputs, double *stats) {
    @autoreleasepool {
        TileContext *c = (__bridge TileContext *)ptr;
        if (!c->inflight) return 4;
        double request = now();
        double resumed;
        if (c->direct) {
            id<MTLCommandBuffer> cmd=c->finalCommand;
            BOOL signaled=NO;
            if (@available(macOS 12.0, *))
                signaled=[c->fence waitUntilSignaledValue:c->generation timeoutMS:25];
            // Failed commands may never signal. A timeout is not success.
            if (!signaled) [cmd waitUntilCompleted];
            resumed=now();
            c->inflight=NO;
            c->finalCommand=nil;
            if (cmd.status==MTLCommandBufferStatusError || c->fence.signaledValue<c->generation)
                return 3;
            memcpy(stats,c->metrics,sizeof(c->metrics));
            stats[1]=resumed-request;
            // Command timestamps may not yet be published at the fence.
            stats[8]=stats[9]=stats[10]=stats[11]=stats[12]=NAN;
        } else {
            dispatch_semaphore_wait(c->event,DISPATCH_TIME_FOREVER);
            resumed = now();
            c->inflight = NO;
            if (c->failure) return c->failure;
            memcpy(stats,c->metrics,sizeof(c->metrics));
            stats[1]+=resumed-request;
            stats[8]+=c->ended-c->started;
            stats[9]=c->started-c->submitted;
            stats[10]=c->notified-c->ended;
            stats[11]=resumed-MAX(request,c->signaled);
            stats[12]=MAX(0.,request-c->signaled);
        }
        if (outputs) for (int k=0; k<3; ++k) {
            id<MTLBuffer> buffer = c->spare[c->last][k];
            memcpy(outputs[k],buffer.contents,buffer.length);
        }
        stats[2]=now()-resumed;
        return 0;
    }
}
