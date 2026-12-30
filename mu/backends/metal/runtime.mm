// Minimal Objective-C++/Metal runtime for mu's Step 1a Metal spike.
//
// Exposes a CPython extension with:
//   - MetalBufferOwner: retained shared-memory MTLBuffer implementing PyBufferProcs
//   - compile_pipeline(source, name): compile MSL and return an opaque capsule
//   - run_pipeline(capsule, buffers, offsets, groups, threads, label, sym):
//     submit a compute dispatch (optional int32 symbol vector at the next
//     buffer index), wait, and report Metal errors as RuntimeError
//   - run_sequence(calls): submit ordered dispatches in one command buffer
//   - available()/device_info()/limits for device discovery.
//
// All command-buffer submissions wait synchronously in Step 1a. Buffers are
// untracked shared unified memory; single-dispatch kernels need no intra-buffer
// barriers, and each sync read observes completed GPU writes.

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace {

typedef struct {
    PyObject_HEAD
    void *buffer;  // retained id<MTLBuffer> (CF ownership), or NULL
    Py_ssize_t length;
    Py_ssize_t shape[1];
    Py_ssize_t strides[1];
} MetalBufferOwner;

static id<MTLDevice> mu_device() {
    static void *raw = nullptr;
    if (raw == nullptr) {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev != nil) {
            raw = (__bridge_retained void *)dev;
        }
    }
    return (__bridge id<MTLDevice>)raw;
}

static id<MTLCommandQueue> mu_queue() {
    static void *raw = nullptr;
    if (raw == nullptr) {
        id<MTLDevice> dev = mu_device();
        if (dev != nil) {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q != nil) {
                raw = (__bridge_retained void *)q;
            }
        }
    }
    return (__bridge id<MTLCommandQueue>)raw;
}

static void owner_dealloc(PyObject *self_obj) {
    auto *self = reinterpret_cast<MetalBufferOwner *>(self_obj);
    if (self->buffer != nullptr) {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)self->buffer;
        self->buffer = nullptr;
        (void)buf;
    }
    Py_TYPE(self_obj)->tp_free(self_obj);
}

static int owner_getbuffer(PyObject *self_obj, Py_buffer *view, int flags) {
    auto *self = reinterpret_cast<MetalBufferOwner *>(self_obj);
    if (self->buffer == nullptr) {
        PyErr_SetString(PyExc_ValueError, "Metal buffer has no backing storage");
        return -1;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)self->buffer;
    void *ptr = [buf contents];
    if (PyBuffer_FillInfo(view, self_obj, ptr, self->length, 0, flags) < 0) {
        return -1;
    }
    view->itemsize = 1;
    view->format = const_cast<char *>("B");
    if (flags & PyBUF_ND) {
        view->ndim = 1;
        view->shape = self->shape;
        view->strides = self->strides;
        view->suboffsets = nullptr;
    }
    return 0;
}

static PyBufferProcs owner_buffer_procs = {
    owner_getbuffer,
    nullptr,
};

static PyObject *owner_sync(PyObject *self, PyObject *Py_UNUSED(args)) {
    (void)self;
    // Step 1a waits for completion before returning from every launch.
    Py_RETURN_NONE;
}

static PyObject *owner_contents_addr(PyObject *self_obj, PyObject *Py_UNUSED(args)) {
    auto *self = reinterpret_cast<MetalBufferOwner *>(self_obj);
    if (self->buffer == nullptr) {
        PyErr_SetString(PyExc_ValueError, "Metal buffer has no backing storage");
        return nullptr;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)self->buffer;
    return PyLong_FromVoidPtr([buf contents]);
}

static PyObject *owner_length_property(PyObject *self_obj, void *) {
    auto *self = reinterpret_cast<MetalBufferOwner *>(self_obj);
    return PyLong_FromSsize_t(self->length);
}

static PyMethodDef owner_methods[] = {
    {"sync", owner_sync, METH_NOARGS, "Wait for pending work on this buffer."},
    {"contents_addr", owner_contents_addr, METH_NOARGS, "Raw shared-memory address."},
    {nullptr, nullptr, 0, nullptr},
};

static PyGetSetDef owner_getset[] = {
    {"length", owner_length_property, nullptr, "Buffer byte length in bytes.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

static PyType_Slot owner_type_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void *>(owner_dealloc)},
    {Py_tp_methods, reinterpret_cast<void *>(owner_methods)},
    {Py_tp_getset, reinterpret_cast<void *>(owner_getset)},
    {Py_bf_getbuffer, reinterpret_cast<void *>(owner_getbuffer)},
    {Py_bf_releasebuffer, nullptr},
    {0, nullptr},
};

static PyType_Spec owner_type_spec = {
    "_metal_runtime.MetalBufferOwner",
    sizeof(MetalBufferOwner),
    0,
    Py_TPFLAGS_DEFAULT,
    owner_type_slots,
};

static PyObject *MetalBufferOwnerTypeObj = nullptr;

static PyObject *new_owner(id<MTLBuffer> buf, Py_ssize_t length) {
    auto *self = PyObject_New(MetalBufferOwner,
                              reinterpret_cast<PyTypeObject *>(MetalBufferOwnerTypeObj));
    if (self == nullptr) {
        return nullptr;
    }
    self->buffer = (__bridge_retained void *)buf;
    self->length = length;
    self->shape[0] = length;
    self->strides[0] = 1;
    return reinterpret_cast<PyObject *>(self);
}

static PyObject *py_available(PyObject *, PyObject *) {
    if (mu_device() == nil) {
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyObject *py_device_info(PyObject *, PyObject *) {
    id<MTLDevice> dev = mu_device();
    if (dev == nil) {
        PyErr_SetString(PyExc_RuntimeError, "no Metal device available");
        return nullptr;
    }
    PyObject *dict = PyDict_New();
    if (dict == nullptr) {
        return nullptr;
    }
    const char *name = [[dev name] UTF8String];
    PyObject *v;
    v = PyUnicode_FromString(name != nullptr ? name : "Metal device");
    if (v == nullptr || PyDict_SetItemString(dict, "name", v) < 0) {
        Py_XDECREF(v);
        Py_DECREF(dict);
        return nullptr;
    }
    Py_DECREF(v);
    v = PyLong_FromUnsignedLongLong((unsigned long long)[dev recommendedMaxWorkingSetSize]);
    if (v == nullptr || PyDict_SetItemString(dict, "recommended_max_working_set_size", v) < 0) {
        Py_XDECREF(v);
        Py_DECREF(dict);
        return nullptr;
    }
    Py_DECREF(v);
    v = PyLong_FromUnsignedLong((unsigned long)[dev maxThreadgroupMemoryLength]);
    if (v == nullptr || PyDict_SetItemString(dict, "max_threadgroup_memory_length", v) < 0) {
        Py_XDECREF(v);
        Py_DECREF(dict);
        return nullptr;
    }
    Py_DECREF(v);
    MTLSize tg = [dev maxThreadsPerThreadgroup];
    PyObject *shape = Py_BuildValue("(KKK)", (unsigned long long)tg.width,
                                    (unsigned long long)tg.height,
                                    (unsigned long long)tg.depth);
    if (shape == nullptr || PyDict_SetItemString(dict, "max_threads_per_threadgroup", shape) < 0) {
        Py_XDECREF(shape);
        Py_DECREF(dict);
        return nullptr;
    }
    Py_DECREF(shape);
    v = PyBool_FromLong([dev hasUnifiedMemory] ? 1 : 0);
    if (v == nullptr || PyDict_SetItemString(dict, "has_unified_memory", v) < 0) {
        Py_XDECREF(v);
        Py_DECREF(dict);
        return nullptr;
    }
    Py_DECREF(v);
    return dict;
}

static PyObject *py_allocate(PyObject *, PyObject *args) {
    Py_ssize_t nbytes = 0;
    if (!PyArg_ParseTuple(args, "n", &nbytes)) {
        return nullptr;
    }
    if (nbytes <= 0) {
        PyErr_SetString(PyExc_ValueError, "Metal allocation size must be positive");
        return nullptr;
    }
    id<MTLDevice> dev = mu_device();
    if (dev == nil) {
        PyErr_SetString(PyExc_RuntimeError, "no Metal device available");
        return nullptr;
    }
    MTLResourceOptions options = MTLResourceStorageModeShared |
                                 MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)nbytes options:options];
    if (buf == nil) {
        PyErr_SetString(PyExc_MemoryError, "failed to allocate Metal buffer");
        return nullptr;
    }
    return new_owner(buf, nbytes);
}

static void pipeline_capsule_destructor(PyObject *capsule) {
    void *ptr = PyCapsule_GetPointer(capsule, "mu.metal.pipeline");
    if (ptr != nullptr) {
        id<MTLComputePipelineState> p = (__bridge_transfer id<MTLComputePipelineState>)ptr;
        (void)p;
    }
}

static PyObject *py_compile_pipeline(PyObject *, PyObject *args) {
    const char *source = nullptr;
    const char *name = nullptr;
    Py_ssize_t source_len = 0;
    Py_ssize_t name_len = 0;
    if (!PyArg_ParseTuple(args, "s#s#", &source, &source_len, &name, &name_len)) {
        return nullptr;
    }
    if (source_len == 0 || name_len == 0) {
        PyErr_SetString(PyExc_ValueError, "kernel source and name must be non-empty");
        return nullptr;
    }
    @autoreleasepool {
        id<MTLDevice> dev = mu_device();
        if (dev == nil) {
            PyErr_SetString(PyExc_RuntimeError, "no Metal device available");
            return nullptr;
        }
        NSString *ns_source = [NSString stringWithUTF8String:source];
        NSString *ns_name = [NSString stringWithUTF8String:name];
        if (ns_source == nil || ns_name == nil) {
            PyErr_SetString(PyExc_UnicodeError, "kernel source/name is not valid UTF-8");
            return nullptr;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [dev newLibraryWithSource:ns_source options:opts error:&error];
        if (library == nil) {
            NSString *desc = error != nil ? [error localizedDescription] : @"unknown Metal compile error";
            PyErr_Format(PyExc_RuntimeError, "Metal shader compile failed: %s", [desc UTF8String]);
            return nullptr;
        }
        id<MTLFunction> function = [library newFunctionWithName:ns_name];
        if (function == nil) {
            PyErr_Format(PyExc_RuntimeError,
                         "Metal kernel function %s not found in library",
                         [ns_name UTF8String]);
            return nullptr;
        }
        id<MTLComputePipelineState> pipeline =
            [dev newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            NSString *desc = error != nil ? [error localizedDescription] : @"unknown Metal pipeline error";
            PyErr_Format(PyExc_RuntimeError, "Metal pipeline creation failed: %s", [desc UTF8String]);
            return nullptr;
        }
        void *retained = (__bridge_retained void *)pipeline;
        PyObject *capsule = PyCapsule_New(retained, "mu.metal.pipeline", pipeline_capsule_destructor);
        if (capsule == nullptr) {
            id<MTLComputePipelineState> p = (__bridge_transfer id<MTLComputePipelineState>)retained;
            (void)p;
            return nullptr;
        }
        return capsule;
    }
}

static bool parse_sym_values(PyObject *sym_obj, Py_ssize_t nbuffers,
                             std::vector<int32_t> &out) {
    out.clear();
    if (sym_obj == nullptr || sym_obj == Py_None) {
        return true;
    }
    PyObject *sym_seq = PySequence_Fast(sym_obj, "sym_vals must be a sequence");
    if (sym_seq == nullptr) {
        return false;
    }
    Py_ssize_t nsym = PySequence_Fast_GET_SIZE(sym_seq);
    if (nbuffers + (nsym > 0 ? 1 : 0) > 31) {
        Py_DECREF(sym_seq);
        PyErr_SetString(PyExc_ValueError, "too many Metal buffer bindings");
        return false;
    }
    for (Py_ssize_t si = 0; si < nsym; ++si) {
        long long val = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(sym_seq, si));
        if ((val == -1 && PyErr_Occurred()) || val < INT32_MIN || val > INT32_MAX) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_ValueError, "sym_vals out of int32 range");
            }
            Py_DECREF(sym_seq);
            return false;
        }
        out.push_back((int32_t)val);
    }
    Py_DECREF(sym_seq);
    return true;
}

static PyObject *py_run_pipeline(PyObject *, PyObject *args) {
    PyObject *capsule = nullptr;
    PyObject *buffers_obj = nullptr;
    PyObject *offsets_obj = nullptr;
    unsigned long long groups = 0;
    unsigned long long threads = 0;
    const char *label = nullptr;
    PyObject *sym_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOKKs|O", &capsule, &buffers_obj, &offsets_obj,
                          &groups, &threads, &label, &sym_obj)) {
        return nullptr;
    }
    void *pipeline_ptr = PyCapsule_GetPointer(capsule, "mu.metal.pipeline");
    if (pipeline_ptr == nullptr) {
        return nullptr;
    }
    PyObject *buffers = PySequence_Fast(buffers_obj, "buffers must be a sequence");
    if (buffers == nullptr) {
        return nullptr;
    }
    PyObject *offsets = PySequence_Fast(offsets_obj, "offsets must be a sequence");
    if (offsets == nullptr) {
        Py_DECREF(buffers);
        return nullptr;
    }
    Py_ssize_t nbuffers = PySequence_Fast_GET_SIZE(buffers);
    if (PySequence_Fast_GET_SIZE(offsets) != nbuffers) {
        Py_DECREF(buffers);
        Py_DECREF(offsets);
        PyErr_SetString(PyExc_ValueError, "buffers and offsets length mismatch");
        return nullptr;
    }
    if (nbuffers > 31) {
        Py_DECREF(buffers);
        Py_DECREF(offsets);
        PyErr_SetString(PyExc_ValueError, "too many Metal buffer bindings");
        return nullptr;
    }
    if (groups == 0 || threads == 0) {
        Py_DECREF(buffers);
        Py_DECREF(offsets);
        PyErr_SetString(PyExc_ValueError, "groups and threads must be positive");
        return nullptr;
    }
    std::vector<int32_t> sym_values;
    if (!parse_sym_values(sym_obj, nbuffers, sym_values)) {
        Py_DECREF(buffers);
        Py_DECREF(offsets);
        return nullptr;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = mu_queue();
        if (queue == nil) {
            Py_DECREF(buffers);
            Py_DECREF(offsets);
            PyErr_SetString(PyExc_RuntimeError, "no Metal command queue available");
            return nullptr;
        }
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd_buf computeCommandEncoder];
        if (cmd_buf == nil || encoder == nil) {
            Py_DECREF(buffers);
            Py_DECREF(offsets);
            PyErr_SetString(PyExc_RuntimeError, "failed to create Metal command encoder");
            return nullptr;
        }
        [encoder setLabel:[NSString stringWithUTF8String:label]];
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline_ptr];
        for (Py_ssize_t i = 0; i < nbuffers; ++i) {
            PyObject *obj = PySequence_Fast_GET_ITEM(buffers, i);
            if (!PyObject_TypeCheck(
                    obj, reinterpret_cast<PyTypeObject *>(MetalBufferOwnerTypeObj))) {
                [encoder endEncoding];
                Py_DECREF(buffers);
                Py_DECREF(offsets);
                PyErr_SetString(PyExc_TypeError, "buffer binding is not a MetalBufferOwner");
                return nullptr;
            }
            auto *owner = reinterpret_cast<MetalBufferOwner *>(obj);
            if (owner->buffer == nullptr) {
                [encoder endEncoding];
                Py_DECREF(buffers);
                Py_DECREF(offsets);
                PyErr_SetString(PyExc_ValueError, "cannot bind zero-length Metal buffer");
                return nullptr;
            }
            PyObject *off_obj = PySequence_Fast_GET_ITEM(offsets, i);
            long long offset = PyLong_AsLongLong(off_obj);
            if (offset == -1 && PyErr_Occurred()) {
                [encoder endEncoding];
                Py_DECREF(buffers);
                Py_DECREF(offsets);
                return nullptr;
            }
            if (offset < 0) {
                [encoder endEncoding];
                Py_DECREF(buffers);
                Py_DECREF(offsets);
                PyErr_SetString(PyExc_ValueError, "buffer offset must be non-negative");
                return nullptr;
            }
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)owner->buffer;
            [encoder setBuffer:buf offset:(NSUInteger)offset atIndex:(NSUInteger)i];
        }
        if (!sym_values.empty()) {
            [encoder setBytes:sym_values.data()
                       length:sym_values.size() * sizeof(int32_t)
                      atIndex:(NSUInteger)nbuffers];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
        if (cmd_buf.status == MTLCommandBufferStatusError) {
            NSString *desc = cmd_buf.error != nil ? [cmd_buf.error localizedDescription]
                                                  : @"unknown Metal command buffer error";
            Py_DECREF(buffers);
            Py_DECREF(offsets);
            PyErr_Format(PyExc_RuntimeError, "Metal command buffer failed: %s", [desc UTF8String]);
            return nullptr;
        }
    }
    Py_DECREF(buffers);
    Py_DECREF(offsets);
    Py_RETURN_NONE;
}


struct MuSequenceCall {
    PyObject *buffers = nullptr;
    PyObject *offsets = nullptr;
    void *pipeline = nullptr;
    unsigned long long groups = 0;
    unsigned long long threads = 0;
    std::string label;
    bool barrier = false;
    std::vector<int32_t> sym_values;
};

static void release_call_refs(std::vector<MuSequenceCall> &calls) {
    for (auto &call : calls) {
        Py_XDECREF(call.buffers);
        Py_XDECREF(call.offsets);
    }
    calls.clear();
}

static PyObject *py_run_sequence(PyObject *, PyObject *args) {
    PyObject *calls_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O", &calls_obj)) {
        return nullptr;
    }
    PyObject *calls_seq = PySequence_Fast(calls_obj, "calls must be a sequence");
    if (calls_seq == nullptr) {
        return nullptr;
    }
    std::vector<MuSequenceCall> calls;
    Py_ssize_t ncalls = PySequence_Fast_GET_SIZE(calls_seq);
    calls.reserve((size_t)ncalls);
    for (Py_ssize_t ci = 0; ci < ncalls; ++ci) {
        PyObject *item = PySequence_Fast_GET_ITEM(calls_seq, ci);
        PyObject *fields = PySequence_Fast(item, "call must be a sequence");
        if (fields == nullptr) {
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        Py_ssize_t nfields = PySequence_Fast_GET_SIZE(fields);
        if (nfields != 7 && nfields != 8) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            PyErr_SetString(PyExc_ValueError, "call needs 7 or 8 fields");
            return nullptr;
        }
        MuSequenceCall call;
        PyObject *pipeline_obj = PySequence_Fast_GET_ITEM(fields, 0);
        PyObject *buffers_obj = PySequence_Fast_GET_ITEM(fields, 1);
        PyObject *offsets_obj = PySequence_Fast_GET_ITEM(fields, 2);
        PyObject *groups_obj = PySequence_Fast_GET_ITEM(fields, 3);
        PyObject *threads_obj = PySequence_Fast_GET_ITEM(fields, 4);
        PyObject *label_obj = PySequence_Fast_GET_ITEM(fields, 5);
        PyObject *barrier_obj = PySequence_Fast_GET_ITEM(fields, 6);
        PyObject *sym_obj = nfields == 8 ? PySequence_Fast_GET_ITEM(fields, 7) : nullptr;
        call.pipeline = PyCapsule_GetPointer(pipeline_obj, "mu.metal.pipeline");
        if (call.pipeline == nullptr) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        call.buffers = PySequence_Fast(buffers_obj, "buffers must be a sequence");
        if (call.buffers == nullptr) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        call.offsets = PySequence_Fast(offsets_obj, "offsets must be a sequence");
        if (call.offsets == nullptr) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        Py_ssize_t nbuffers = PySequence_Fast_GET_SIZE(call.buffers);
        if (PySequence_Fast_GET_SIZE(call.offsets) != nbuffers || nbuffers > 31) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            PyErr_SetString(PyExc_ValueError, "invalid buffer/offset bindings");
            return nullptr;
        }
        for (Py_ssize_t bi = 0; bi < nbuffers; ++bi) {
            PyObject *obj = PySequence_Fast_GET_ITEM(call.buffers, bi);
            if (!PyObject_TypeCheck(
                    obj, reinterpret_cast<PyTypeObject *>(MetalBufferOwnerTypeObj)) ||
                reinterpret_cast<MetalBufferOwner *>(obj)->buffer == nullptr) {
                Py_DECREF(fields);
                release_call_refs(calls);
                Py_DECREF(calls_seq);
                PyErr_SetString(PyExc_TypeError, "invalid Metal buffer binding");
                return nullptr;
            }
            long long offset = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(call.offsets, bi));
            if ((offset == -1 && PyErr_Occurred()) || offset < 0) {
                Py_DECREF(fields);
                release_call_refs(calls);
                Py_DECREF(calls_seq);
                if (!PyErr_Occurred()) {
                    PyErr_SetString(PyExc_ValueError, "negative buffer offset");
                }
                return nullptr;
            }
        }
        call.groups = PyLong_AsUnsignedLongLong(groups_obj);
        if (PyErr_Occurred()) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        call.threads = PyLong_AsUnsignedLongLong(threads_obj);
        if (PyErr_Occurred() || call.groups == 0 || call.threads == 0) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_ValueError, "groups/threads must be positive");
            }
            return nullptr;
        }
        const char *label = PyUnicode_AsUTF8(label_obj);
        if (label == nullptr) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        call.label = label;
        call.barrier = PyObject_IsTrue(barrier_obj) == 1;
        if (PyErr_Occurred()) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        if (!parse_sym_values(sym_obj, nbuffers, call.sym_values)) {
            Py_DECREF(fields);
            release_call_refs(calls);
            Py_DECREF(calls_seq);
            return nullptr;
        }
        Py_DECREF(fields);
        calls.push_back(std::move(call));
    }
    Py_DECREF(calls_seq);
    if (calls.empty()) {
        Py_RETURN_NONE;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = mu_queue();
        if (queue == nil) {
            release_call_refs(calls);
            PyErr_SetString(PyExc_RuntimeError, "no Metal command queue available");
            return nullptr;
        }
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd_buf computeCommandEncoder];
        if (cmd_buf == nil || encoder == nil) {
            release_call_refs(calls);
            PyErr_SetString(PyExc_RuntimeError, "failed to create Metal command encoder");
            return nullptr;
        }
        [encoder setLabel:@"mu.program"];
        for (size_t ci = 0; ci < calls.size(); ++ci) {
            auto &call = calls[ci];
            if (ci > 0 && call.barrier) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)call.pipeline];
            Py_ssize_t nbuffers = PySequence_Fast_GET_SIZE(call.buffers);
            for (Py_ssize_t bi = 0; bi < nbuffers; ++bi) {
                PyObject *obj = PySequence_Fast_GET_ITEM(call.buffers, bi);
                auto *owner = reinterpret_cast<MetalBufferOwner *>(obj);
                PyObject *off_obj = PySequence_Fast_GET_ITEM(call.offsets, bi);
                long long offset = PyLong_AsLongLong(off_obj);
                id<MTLBuffer> buf = (__bridge id<MTLBuffer>)owner->buffer;
                [encoder setBuffer:buf offset:(NSUInteger)offset atIndex:(NSUInteger)bi];
            }
            if (!call.sym_values.empty()) {
                [encoder setBytes:call.sym_values.data()
                           length:call.sym_values.size() * sizeof(int32_t)
                          atIndex:(NSUInteger)nbuffers];
            }
            [encoder dispatchThreadgroups:MTLSizeMake(call.groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(call.threads, 1, 1)];
        }
        [encoder endEncoding];
        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
        if (cmd_buf.status == MTLCommandBufferStatusError) {
            NSString *desc = cmd_buf.error != nil ? [cmd_buf.error localizedDescription]
                                                  : @"unknown Metal command buffer error";
            release_call_refs(calls);
            PyErr_Format(PyExc_RuntimeError, "Metal command buffer failed: %s", [desc UTF8String]);
            return nullptr;
        }
    }
    release_call_refs(calls);
    Py_RETURN_NONE;
}

static PyMethodDef module_methods[] = {
    {"available", py_available, METH_NOARGS, "True when a Metal device is available."},
    {"device_info", py_device_info, METH_NOARGS, "Query Metal device limits."},
    {"allocate", py_allocate, METH_VARARGS, "Allocate a shared Metal buffer owner."},
    {"compile_pipeline", py_compile_pipeline, METH_VARARGS,
     "Compile MSL source and a named kernel into a pipeline capsule."},
    {"run_pipeline", py_run_pipeline, METH_VARARGS,
     "Submit one compute dispatch and wait for completion."},
    {"run_sequence", py_run_sequence, METH_VARARGS,
     "Submit ordered dispatches in one command buffer and wait once."},
    {nullptr, nullptr, 0, nullptr},
};

static PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_metal_runtime",
    "Minimal Objective-C++/Metal runtime for mu.",
    -1,
    module_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__metal_runtime(void) {
    MetalBufferOwnerTypeObj = PyType_FromSpec(&owner_type_spec);
    if (MetalBufferOwnerTypeObj == nullptr) {
        return nullptr;
    }
    PyObject *m = PyModule_Create(&module_def);
    if (m == nullptr) {
        Py_DECREF(MetalBufferOwnerTypeObj);
        return nullptr;
    }
    if (PyModule_AddObject(m, "MetalBufferOwner", MetalBufferOwnerTypeObj) < 0) {
        Py_DECREF(MetalBufferOwnerTypeObj);
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
