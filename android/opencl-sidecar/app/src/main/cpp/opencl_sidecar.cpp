#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <jni.h>
#include <stdlib.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace {

using cl_int = std::int32_t;
using cl_uint = std::uint32_t;
using cl_bool = cl_uint;
using cl_ulong = std::uint64_t;
using cl_device_type = std::uint64_t;
using cl_mem_flags = std::uint64_t;
using cl_context_properties = std::intptr_t;
using cl_command_queue_properties = std::uint64_t;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_mem = void*;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_int CL_DEVICE_NOT_FOUND = -1;
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_VENDOR = 0x102C;
constexpr cl_uint CL_DEVICE_VERSION = 0x102F;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_mem_flags CL_MEM_WRITE_ONLY = (1ULL << 1);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ULL << 2);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);
constexpr cl_uint CL_TRUE = 1;

constexpr std::uint32_t kMagic = 0x314D4344;
constexpr std::uint16_t kVersion = 1;
constexpr std::uint16_t kProbe = 1;
constexpr std::uint16_t kVectorAdd = 2;
constexpr std::uint16_t kMatmul = 3;
constexpr std::uint32_t kMaxFrameBytes = 4U * 1024U * 1024U;
constexpr std::uint32_t kMaxVectorElements = 65536;
constexpr std::uint32_t kMaxMatrixDimension = 256;
constexpr char kSocketName[] = "dcm01-opencl-sidecar-v1";

#pragma pack(push, 1)
struct RequestHeader {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t operation;
    std::uint32_t payload_bytes;
};

struct ResponseHeader {
    std::uint32_t magic;
    std::uint16_t version;
    std::int16_t status;
    std::uint32_t payload_bytes;
};

struct ProbeResponse {
    std::uint32_t compute_units;
    std::uint32_t max_work_group_size;
    std::uint64_t global_mem_bytes;
    char name[128];
    char vendor[128];
    char version[128];
};
#pragma pack(pop)

std::atomic<bool> g_running{false};
std::atomic<int> g_server_fd{-1};

bool read_all(int fd, void* output, std::size_t size) {
    auto* cursor = static_cast<std::uint8_t*>(output);
    std::size_t completed = 0;
    while (completed < size) {
        const ssize_t count = recv(fd, cursor + completed, size - completed, 0);
        if (count == 0) return false;
        if (count < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        completed += static_cast<std::size_t>(count);
    }
    return true;
}

bool write_all(int fd, const void* input, std::size_t size) {
    const auto* cursor = static_cast<const std::uint8_t*>(input);
    std::size_t completed = 0;
    while (completed < size) {
        const ssize_t count = send(fd, cursor + completed, size - completed, MSG_NOSIGNAL);
        if (count < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (count == 0) return false;
        completed += static_cast<std::size_t>(count);
    }
    return true;
}

bool send_response(int fd, std::int16_t status, const void* payload, std::uint32_t size) {
    if (size > kMaxFrameBytes) return false;
    const ResponseHeader header{kMagic, kVersion, status, size};
    if (!write_all(fd, &header, sizeof(header))) return false;
    return size == 0 || write_all(fd, payload, size);
}

bool send_error(int fd, std::int16_t status, const std::string& message) {
    const std::string bounded = message.substr(0, 512);
    return send_response(
        fd,
        status,
        bounded.data(),
        static_cast<std::uint32_t>(bounded.size())
    );
}

class OpenClEngine {
public:
    ~OpenClEngine() { release(); }

    bool initialize(std::string& error) {
        if (library_ != nullptr) return true;
        library_ = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        if (library_ == nullptr) {
            error = std::string("dlopen(libOpenCL.so) failed: ") + dlerror();
            return false;
        }

#define LOAD_CL(member, symbol)                                                       \
        member = reinterpret_cast<decltype(member)>(dlsym(library_, symbol));          \
        if (member == nullptr) {                                                       \
            error = std::string("OpenCL symbol missing: ") + symbol;                  \
            release();                                                                \
            return false;                                                             \
        }

        LOAD_CL(get_platform_ids_, "clGetPlatformIDs");
        LOAD_CL(get_device_ids_, "clGetDeviceIDs");
        LOAD_CL(get_device_info_, "clGetDeviceInfo");
        LOAD_CL(create_context_, "clCreateContext");
        LOAD_CL(create_command_queue_, "clCreateCommandQueue");
        LOAD_CL(create_program_with_source_, "clCreateProgramWithSource");
        LOAD_CL(build_program_, "clBuildProgram");
        LOAD_CL(get_program_build_info_, "clGetProgramBuildInfo");
        LOAD_CL(create_kernel_, "clCreateKernel");
        LOAD_CL(create_buffer_, "clCreateBuffer");
        LOAD_CL(set_kernel_arg_, "clSetKernelArg");
        LOAD_CL(enqueue_nd_range_kernel_, "clEnqueueNDRangeKernel");
        LOAD_CL(enqueue_read_buffer_, "clEnqueueReadBuffer");
        LOAD_CL(finish_, "clFinish");
        LOAD_CL(release_mem_object_, "clReleaseMemObject");
        LOAD_CL(release_kernel_, "clReleaseKernel");
        LOAD_CL(release_program_, "clReleaseProgram");
        LOAD_CL(release_command_queue_, "clReleaseCommandQueue");
        LOAD_CL(release_context_, "clReleaseContext");
#undef LOAD_CL

        cl_uint platform_count = 0;
        cl_int result = get_platform_ids_(0, nullptr, &platform_count);
        if (result != CL_SUCCESS || platform_count == 0) {
            error = "OpenCL reports no platforms";
            release();
            return false;
        }
        std::vector<cl_platform_id> platforms(platform_count);
        result = get_platform_ids_(platform_count, platforms.data(), nullptr);
        if (result != CL_SUCCESS) {
            error = "clGetPlatformIDs failed";
            release();
            return false;
        }

        for (cl_platform_id platform : platforms) {
            cl_uint device_count = 0;
            result = get_device_ids_(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
            if (result == CL_DEVICE_NOT_FOUND || device_count == 0) continue;
            if (result != CL_SUCCESS) continue;
            result = get_device_ids_(platform, CL_DEVICE_TYPE_GPU, 1, &device_, nullptr);
            if (result == CL_SUCCESS && device_ != nullptr) break;
            device_ = nullptr;
        }
        if (device_ == nullptr) {
            error = "no OpenCL GPU device was exposed; CPU fallback is intentionally disabled";
            release();
            return false;
        }

        cl_int create_error = CL_SUCCESS;
        context_ = create_context_(nullptr, 1, &device_, nullptr, nullptr, &create_error);
        if (create_error != CL_SUCCESS || context_ == nullptr) {
            error = "clCreateContext failed";
            release();
            return false;
        }
        queue_ = create_command_queue_(context_, device_, 0, &create_error);
        if (create_error != CL_SUCCESS || queue_ == nullptr) {
            error = "clCreateCommandQueue failed";
            release();
            return false;
        }

        const char* source = R"CLC(
            __kernel void dcm_vector_add(
                __global const float* left,
                __global const float* right,
                __global float* output,
                const uint count
            ) {
                const size_t index = get_global_id(0);
                if (index < count) output[index] = left[index] + right[index];
            }

            __kernel void dcm_matmul(
                __global const float* left,
                __global const float* right,
                __global float* output,
                const uint rows,
                const uint inner,
                const uint columns
            ) {
                const uint column = (uint)get_global_id(0);
                const uint row = (uint)get_global_id(1);
                if (row >= rows || column >= columns) return;
                float sum = 0.0f;
                for (uint index = 0; index < inner; ++index) {
                    sum += left[row * inner + index] * right[index * columns + column];
                }
                output[row * columns + column] = sum;
            }
        )CLC";
        const std::size_t source_length = std::strlen(source);
        program_ = create_program_with_source_(
            context_, 1, &source, &source_length, &create_error
        );
        if (create_error != CL_SUCCESS || program_ == nullptr) {
            error = "clCreateProgramWithSource failed";
            release();
            return false;
        }
        result = build_program_(program_, 1, &device_, nullptr, nullptr, nullptr);
        if (result != CL_SUCCESS) {
            std::size_t log_size = 0;
            get_program_build_info_(
                program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size
            );
            std::vector<char> log(std::min<std::size_t>(log_size, 4096) + 1, '\0');
            if (log_size > 0) {
                get_program_build_info_(
                    program_, device_, CL_PROGRAM_BUILD_LOG,
                    log.size() - 1, log.data(), nullptr
                );
            }
            error = std::string("OpenCL kernel build failed: ") + log.data();
            release();
            return false;
        }
        vector_kernel_ = create_kernel_(program_, "dcm_vector_add", &create_error);
        if (create_error != CL_SUCCESS || vector_kernel_ == nullptr) {
            error = "could not create vector_add kernel";
            release();
            return false;
        }
        matmul_kernel_ = create_kernel_(program_, "dcm_matmul", &create_error);
        if (create_error != CL_SUCCESS || matmul_kernel_ == nullptr) {
            error = "could not create matmul kernel";
            release();
            return false;
        }
        fill_probe();
        return true;
    }

    ProbeResponse probe() const { return probe_; }

    bool vector_add(
        const std::vector<float>& left,
        const std::vector<float>& right,
        std::vector<float>& output,
        std::string& error
    ) {
        if (left.empty() || left.size() != right.size() || left.size() > kMaxVectorElements) {
            error = "invalid vector size";
            return false;
        }
        cl_int status = CL_SUCCESS;
        cl_mem left_buffer = create_buffer_(
            context_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            left.size() * sizeof(float), const_cast<float*>(left.data()), &status
        );
        if (status != CL_SUCCESS || left_buffer == nullptr) {
            error = "OpenCL left vector allocation failed";
            return false;
        }
        cl_mem right_buffer = create_buffer_(
            context_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            right.size() * sizeof(float), const_cast<float*>(right.data()), &status
        );
        if (status != CL_SUCCESS || right_buffer == nullptr) {
            release_mem_object_(left_buffer);
            error = "OpenCL right vector allocation failed";
            return false;
        }
        cl_mem output_buffer = create_buffer_(
            context_, CL_MEM_WRITE_ONLY, left.size() * sizeof(float), nullptr, &status
        );
        if (status != CL_SUCCESS || output_buffer == nullptr) {
            release_mem_object_(left_buffer);
            release_mem_object_(right_buffer);
            error = "OpenCL output vector allocation failed";
            return false;
        }

        const cl_uint count = static_cast<cl_uint>(left.size());
        status = set_kernel_arg_(vector_kernel_, 0, sizeof(left_buffer), &left_buffer);
        status |= set_kernel_arg_(vector_kernel_, 1, sizeof(right_buffer), &right_buffer);
        status |= set_kernel_arg_(vector_kernel_, 2, sizeof(output_buffer), &output_buffer);
        status |= set_kernel_arg_(vector_kernel_, 3, sizeof(count), &count);
        const std::size_t global_size = left.size();
        if (status == CL_SUCCESS) {
            status = enqueue_nd_range_kernel_(
                queue_, vector_kernel_, 1, nullptr, &global_size, nullptr, 0, nullptr, nullptr
            );
        }
        if (status == CL_SUCCESS) status = finish_(queue_);
        output.resize(left.size());
        if (status == CL_SUCCESS) {
            status = enqueue_read_buffer_(
                queue_, output_buffer, CL_TRUE, 0, output.size() * sizeof(float),
                output.data(), 0, nullptr, nullptr
            );
        }
        release_mem_object_(left_buffer);
        release_mem_object_(right_buffer);
        release_mem_object_(output_buffer);
        if (status != CL_SUCCESS) {
            error = "OpenCL vector_add execution failed";
            return false;
        }
        return true;
    }

    bool matmul(
        const std::vector<float>& left,
        const std::vector<float>& right,
        std::uint32_t rows,
        std::uint32_t inner,
        std::uint32_t columns,
        std::vector<float>& output,
        std::string& error
    ) {
        if (rows == 0 || inner == 0 || columns == 0
            || rows > kMaxMatrixDimension || inner > kMaxMatrixDimension
            || columns > kMaxMatrixDimension
            || left.size() != static_cast<std::size_t>(rows) * inner
            || right.size() != static_cast<std::size_t>(inner) * columns) {
            error = "invalid matrix dimensions";
            return false;
        }
        cl_int status = CL_SUCCESS;
        cl_mem left_buffer = create_buffer_(
            context_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            left.size() * sizeof(float), const_cast<float*>(left.data()), &status
        );
        if (status != CL_SUCCESS || left_buffer == nullptr) {
            error = "OpenCL matrix A allocation failed";
            return false;
        }
        cl_mem right_buffer = create_buffer_(
            context_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            right.size() * sizeof(float), const_cast<float*>(right.data()), &status
        );
        if (status != CL_SUCCESS || right_buffer == nullptr) {
            release_mem_object_(left_buffer);
            error = "OpenCL matrix B allocation failed";
            return false;
        }
        const std::size_t output_count = static_cast<std::size_t>(rows) * columns;
        cl_mem output_buffer = create_buffer_(
            context_, CL_MEM_WRITE_ONLY, output_count * sizeof(float), nullptr, &status
        );
        if (status != CL_SUCCESS || output_buffer == nullptr) {
            release_mem_object_(left_buffer);
            release_mem_object_(right_buffer);
            error = "OpenCL matrix output allocation failed";
            return false;
        }

        status = set_kernel_arg_(matmul_kernel_, 0, sizeof(left_buffer), &left_buffer);
        status |= set_kernel_arg_(matmul_kernel_, 1, sizeof(right_buffer), &right_buffer);
        status |= set_kernel_arg_(matmul_kernel_, 2, sizeof(output_buffer), &output_buffer);
        status |= set_kernel_arg_(matmul_kernel_, 3, sizeof(rows), &rows);
        status |= set_kernel_arg_(matmul_kernel_, 4, sizeof(inner), &inner);
        status |= set_kernel_arg_(matmul_kernel_, 5, sizeof(columns), &columns);
        const std::size_t global_size[2] = {columns, rows};
        if (status == CL_SUCCESS) {
            status = enqueue_nd_range_kernel_(
                queue_, matmul_kernel_, 2, nullptr, global_size, nullptr, 0, nullptr, nullptr
            );
        }
        if (status == CL_SUCCESS) status = finish_(queue_);
        output.resize(output_count);
        if (status == CL_SUCCESS) {
            status = enqueue_read_buffer_(
                queue_, output_buffer, CL_TRUE, 0, output_count * sizeof(float),
                output.data(), 0, nullptr, nullptr
            );
        }
        release_mem_object_(left_buffer);
        release_mem_object_(right_buffer);
        release_mem_object_(output_buffer);
        if (status != CL_SUCCESS) {
            error = "OpenCL matmul execution failed";
            return false;
        }
        return true;
    }

private:
    using GetPlatformIDs = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
    using GetDeviceIDs = cl_int (*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    using GetDeviceInfo = cl_int (*)(cl_device_id, cl_uint, std::size_t, void*, std::size_t*);
    using CreateContext = cl_context (*)(const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, std::size_t, void*), void*, cl_int*);
    using CreateCommandQueue = cl_command_queue (*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
    using CreateProgramWithSource = cl_program (*)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*);
    using BuildProgram = cl_int (*)(cl_program, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*);
    using GetProgramBuildInfo = cl_int (*)(cl_program, cl_device_id, cl_uint, std::size_t, void*, std::size_t*);
    using CreateKernel = cl_kernel (*)(cl_program, const char*, cl_int*);
    using CreateBuffer = cl_mem (*)(cl_context, cl_mem_flags, std::size_t, void*, cl_int*);
    using SetKernelArg = cl_int (*)(cl_kernel, cl_uint, std::size_t, const void*);
    using EnqueueNDRangeKernel = cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*, const std::size_t*, cl_uint, const void*, void*);
    using EnqueueReadBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, void*, cl_uint, const void*, void*);
    using Finish = cl_int (*)(cl_command_queue);
    using ReleaseMemObject = cl_int (*)(cl_mem);
    using ReleaseKernel = cl_int (*)(cl_kernel);
    using ReleaseProgram = cl_int (*)(cl_program);
    using ReleaseCommandQueue = cl_int (*)(cl_command_queue);
    using ReleaseContext = cl_int (*)(cl_context);

    void fill_probe() {
        probe_ = {};
        std::size_t work_group = 0;
        cl_uint compute_units = 0;
        cl_ulong global_memory = 0;
        get_device_info_(device_, CL_DEVICE_NAME, sizeof(probe_.name), probe_.name, nullptr);
        get_device_info_(device_, CL_DEVICE_VENDOR, sizeof(probe_.vendor), probe_.vendor, nullptr);
        get_device_info_(device_, CL_DEVICE_VERSION, sizeof(probe_.version), probe_.version, nullptr);
        get_device_info_(device_, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, nullptr);
        get_device_info_(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(work_group), &work_group, nullptr);
        get_device_info_(device_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_memory), &global_memory, nullptr);
        probe_.compute_units = compute_units;
        probe_.max_work_group_size = static_cast<std::uint32_t>(
            std::min<std::size_t>(work_group, UINT32_MAX)
        );
        probe_.global_mem_bytes = global_memory;
        probe_.name[sizeof(probe_.name) - 1] = '\0';
        probe_.vendor[sizeof(probe_.vendor) - 1] = '\0';
        probe_.version[sizeof(probe_.version) - 1] = '\0';
    }

    void release() {
        if (vector_kernel_ != nullptr && release_kernel_ != nullptr) release_kernel_(vector_kernel_);
        if (matmul_kernel_ != nullptr && release_kernel_ != nullptr) release_kernel_(matmul_kernel_);
        if (program_ != nullptr && release_program_ != nullptr) release_program_(program_);
        if (queue_ != nullptr && release_command_queue_ != nullptr) release_command_queue_(queue_);
        if (context_ != nullptr && release_context_ != nullptr) release_context_(context_);
        vector_kernel_ = nullptr;
        matmul_kernel_ = nullptr;
        program_ = nullptr;
        queue_ = nullptr;
        context_ = nullptr;
        device_ = nullptr;
        if (library_ != nullptr) dlclose(library_);
        library_ = nullptr;
    }

    void* library_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel vector_kernel_ = nullptr;
    cl_kernel matmul_kernel_ = nullptr;
    ProbeResponse probe_{};

    GetPlatformIDs get_platform_ids_ = nullptr;
    GetDeviceIDs get_device_ids_ = nullptr;
    GetDeviceInfo get_device_info_ = nullptr;
    CreateContext create_context_ = nullptr;
    CreateCommandQueue create_command_queue_ = nullptr;
    CreateProgramWithSource create_program_with_source_ = nullptr;
    BuildProgram build_program_ = nullptr;
    GetProgramBuildInfo get_program_build_info_ = nullptr;
    CreateKernel create_kernel_ = nullptr;
    CreateBuffer create_buffer_ = nullptr;
    SetKernelArg set_kernel_arg_ = nullptr;
    EnqueueNDRangeKernel enqueue_nd_range_kernel_ = nullptr;
    EnqueueReadBuffer enqueue_read_buffer_ = nullptr;
    Finish finish_ = nullptr;
    ReleaseMemObject release_mem_object_ = nullptr;
    ReleaseKernel release_kernel_ = nullptr;
    ReleaseProgram release_program_ = nullptr;
    ReleaseCommandQueue release_command_queue_ = nullptr;
    ReleaseContext release_context_ = nullptr;
};

bool process_client(int fd, uid_t allowed_uid, OpenClEngine& engine) {
    struct PeerCredentials {
        pid_t pid;
        uid_t uid;
        gid_t gid;
    } credentials{};
    socklen_t credential_size = sizeof(credentials);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &credentials, &credential_size) != 0
        || credential_size != sizeof(credentials)
        || credentials.uid != allowed_uid) {
        send_error(fd, -3, "peer UID is not the configured Termux application UID");
        return false;
    }

    while (g_running.load()) {
        RequestHeader header{};
        if (!read_all(fd, &header, sizeof(header))) return true;
        if (header.magic != kMagic || header.version != kVersion
            || header.payload_bytes > kMaxFrameBytes) {
            send_error(fd, -1, "invalid request header or frame size");
            return false;
        }
        std::vector<std::uint8_t> payload(header.payload_bytes);
        if (!payload.empty() && !read_all(fd, payload.data(), payload.size())) return false;

        if (header.operation == kProbe) {
            if (!payload.empty()) {
                send_error(fd, -1, "probe operation does not accept a payload");
                return true;
            }
            const ProbeResponse result = engine.probe();
            if (!send_response(fd, 0, &result, sizeof(result))) return false;
            return true;
        }

        if (header.operation == kVectorAdd) {
            if (payload.size() < sizeof(std::uint32_t)) {
                send_error(fd, -1, "vector_add payload is truncated");
                return true;
            }
            std::uint32_t count = 0;
            std::memcpy(&count, payload.data(), sizeof(count));
            const std::size_t expected = sizeof(count)
                + static_cast<std::size_t>(count) * 2 * sizeof(float);
            if (count == 0 || count > kMaxVectorElements || payload.size() != expected) {
                send_error(fd, -1, "vector_add dimensions exceed the supported bound");
                return true;
            }
            std::vector<float> left(count), right(count), output;
            const auto* values = payload.data() + sizeof(count);
            std::memcpy(left.data(), values, count * sizeof(float));
            std::memcpy(right.data(), values + count * sizeof(float), count * sizeof(float));
            std::string error;
            if (!engine.vector_add(left, right, output, error)) {
                send_error(fd, -2, error);
                return true;
            }
            if (!send_response(
                    fd, 0, output.data(),
                    static_cast<std::uint32_t>(output.size() * sizeof(float)))) return false;
            return true;
        }

        if (header.operation == kMatmul) {
            if (payload.size() < 3 * sizeof(std::uint32_t)) {
                send_error(fd, -1, "matmul payload is truncated");
                return true;
            }
            std::uint32_t dimensions[3]{};
            std::memcpy(dimensions, payload.data(), sizeof(dimensions));
            const std::uint32_t rows = dimensions[0];
            const std::uint32_t inner = dimensions[1];
            const std::uint32_t columns = dimensions[2];
            if (rows == 0 || inner == 0 || columns == 0
                || rows > kMaxMatrixDimension || inner > kMaxMatrixDimension
                || columns > kMaxMatrixDimension) {
                send_error(fd, -1, "matmul dimensions exceed the supported bound");
                return true;
            }
            const std::size_t left_count = static_cast<std::size_t>(rows) * inner;
            const std::size_t right_count = static_cast<std::size_t>(inner) * columns;
            const std::size_t expected = sizeof(dimensions)
                + (left_count + right_count) * sizeof(float);
            if (payload.size() != expected) {
                send_error(fd, -1, "matmul payload size does not match its dimensions");
                return true;
            }
            std::vector<float> left(left_count), right(right_count), output;
            const auto* values = payload.data() + sizeof(dimensions);
            std::memcpy(left.data(), values, left_count * sizeof(float));
            std::memcpy(right.data(), values + left_count * sizeof(float), right_count * sizeof(float));
            std::string error;
            if (!engine.matmul(left, right, rows, inner, columns, output, error)) {
                send_error(fd, -2, error);
                return true;
            }
            if (!send_response(
                    fd, 0, output.data(),
                    static_cast<std::uint32_t>(output.size() * sizeof(float)))) return false;
            return true;
        }

        send_error(fd, -1, "operation is not allowlisted");
        return true;
    }
    return true;
}

int run_server(int allowed_uid) {
    if (allowed_uid <= 0) return -1;
    bool expected = false;
    if (!g_running.compare_exchange_strong(expected, true)) return -2;

    OpenClEngine engine;
    std::string error;
    if (!engine.initialize(error)) {
        g_running.store(false);
        return -3;
    }

    const int server_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (server_fd < 0) {
        g_running.store(false);
        return -4;
    }
    g_server_fd.store(server_fd);

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    address.sun_path[0] = '\0';
    const std::size_t name_length = std::strlen(kSocketName);
    std::memcpy(address.sun_path + 1, kSocketName, name_length);
    const socklen_t address_length = static_cast<socklen_t>(
        offsetof(sockaddr_un, sun_path) + 1 + name_length
    );
    if (bind(server_fd, reinterpret_cast<sockaddr*>(&address), address_length) != 0
        || listen(server_fd, 4) != 0) {
        g_running.store(false);
        g_server_fd.store(-1);
        close(server_fd);
        return -5;
    }

    while (g_running.load()) {
        const int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            if (!g_running.load()) break;
            continue;
        }
        const timeval client_timeout{10, 0};
        if (setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO,
                       &client_timeout, sizeof(client_timeout)) != 0
            || setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO,
                          &client_timeout, sizeof(client_timeout)) != 0) {
            close(client_fd);
            continue;
        }
        process_client(client_fd, static_cast<uid_t>(allowed_uid), engine);
        close(client_fd);
    }

    g_running.store(false);
    g_server_fd.store(-1);
    shutdown(server_fd, SHUT_RDWR);
    close(server_fd);
    return 0;
}

void stop_server() {
    g_running.store(false);
    const int fd = g_server_fd.load();
    if (fd >= 0) shutdown(fd, SHUT_RDWR);
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int Java_org_dcm01_openclsidecar_NativeBridge_nativeRunServer(
    void*, void*, int allowed_uid
) {
    return run_server(allowed_uid);
}

extern "C" __attribute__((visibility("default")))
void Java_org_dcm01_openclsidecar_NativeBridge_nativeStopServer(void*, void*) {
    stop_server();
}

extern "C" __attribute__((visibility("default")))
jint Java_org_dcm01_openclsidecar_NativeBridge_nativeConfigureQnnRuntime(
    JNIEnv* environment, jobject, jstring runtime_directory
) {
    if (runtime_directory == nullptr) return EINVAL;
    const char* directory = environment->GetStringUTFChars(runtime_directory, nullptr);
    if (directory == nullptr) return ENOMEM;
    const int result = ::setenv("ADSP_LIBRARY_PATH", directory, 1);
    const int error = result == 0 ? 0 : errno;
    environment->ReleaseStringUTFChars(runtime_directory, directory);
    return static_cast<jint>(error);
}
