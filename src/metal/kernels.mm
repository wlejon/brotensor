#import "internal.h"

#include <stdexcept>
#include <string>

namespace brotensor::metal_impl {

// macOS keeps what this compiles in its own cache, per application. An
// MTLBinaryArchive on top of that saves no time, is written unsafely by
// several processes at once, and leaves a copy of itself under
// com.apple.gpuarchiver for each version.
id<MTLComputePipelineState> compile_pipeline(NSString* msl_source,
                                             NSString* function_name) {
    @autoreleasepool {
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        id<MTLDevice> dev = device();
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl_source
                                               options:opts
                                                 error:&err];
        if (!lib) {
            std::string m = "Metal: MSL compile failed for ";
            m += [function_name UTF8String];
            if (err) { m += ": "; m += [[err localizedDescription] UTF8String]; }
            throw std::runtime_error(m);
        }
        id<MTLFunction> fn = [lib newFunctionWithName:function_name];
        if (!fn) {
            std::string m = "Metal: function not found: ";
            m += [function_name UTF8String];
            throw std::runtime_error(m);
        }

        NSError* perr = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
        if (!pso) {
            std::string m = "Metal: pipeline build failed for ";
            m += [function_name UTF8String];
            if (perr) { m += ": "; m += [[perr localizedDescription] UTF8String]; }
            throw std::runtime_error(m);
        }
        return pso;
    }
}

}  // namespace brotensor::metal_impl
