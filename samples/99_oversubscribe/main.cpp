/*
// Copyright (c) 2026 Ben Ashbaugh
//
// SPDX-License-Identifier: MIT
*/

#include <popl/popl.hpp>

#include <CL/opencl.hpp>

#include <chrono>

#include "util.hpp"

const size_t    gwx = 1024*1024;

static const char kernelString[] = R"CLC(
kernel void TestKernel(
    global uint* dst0,
    global uint* dst1,
    global uint* dst2,
    global uint* dst3,
    global uint* dst4,
    global uint* dst5,
    global uint* dst6,
    global uint* dst7 )
{
    uint id = get_global_id(0);
    dst0[id] =
    dst1[id] =
    dst2[id] =
    dst3[id] =
    dst4[id] =
    dst5[id] =
    dst6[id] =
    dst7[id] = id;
}
)CLC";

int main(int argc, char** argv)
{
    bool verbose = false;
    int platformIndex = 0;
    int deviceIndex = 0;

    bool useHost = false;
    bool useForceHost = false;
    size_t allocSize = 1;

    {
        popl::OptionParser op("Supported Options");
        op.add<popl::Switch, popl::Attribute::advanced>("v", "verbose", "Verbose Output", &verbose);
        op.add<popl::Value<int>>("p", "platform", "Platform Index", platformIndex, &platformIndex);
        op.add<popl::Value<int>>("d", "device", "Device Index", deviceIndex, &deviceIndex);
        op.add<popl::Switch>("h", "host", "Use Host Allocations", &useHost);
        op.add<popl::Switch>("f", "forcehost", "Use Forced Host Allocations", &useForceHost);
        op.add<popl::Value<size_t>>("s", "size", "Size per Allocation (GB)", allocSize, &allocSize);

        bool printUsage = false;
        try {
            op.parse(argc, argv);
        } catch (std::exception& e) {
            fprintf(stderr, "Error: %s\n\n", e.what());
            printUsage = true;
        }

        if (printUsage || !op.unknown_options().empty() || !op.non_option_args().empty()) {
            fprintf(stderr,
                "Usage: oversubscrube [options]\n"
                "%s", op.help().c_str());
            return -1;
        }
    }

    allocSize *= (1024UL * 1024UL * 1024UL);

    cl::Device device;
    if (!setupDevice(device, platformIndex, deviceIndex, verbose)) {
        return -1;
    }

    const size_t deviceMemSize = device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
    printf("Total memory for device: %zu (%f GB)\n",
        deviceMemSize,
        deviceMemSize / 1024.0f / 1024.0f / 1024.0f );

    const size_t deviceMaxMemAllocSize = device.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>();
    printf("Device maximum memory allocation size: %zu (%f GB)\n",
        deviceMaxMemAllocSize,
        deviceMaxMemAllocSize / 1024.0f / 1024.0f / 1024.0f );

    cl::Context context{device};
    cl::CommandQueue commandQueue{context, device};

    cl::Program program{ context, kernelString };
    program.build();
    cl::Kernel kernel = cl::Kernel{ program, "TestKernel" };

    size_t total = 0;

    std::vector<cl::Buffer> allocs(8);

    cl_mem_flags flags = 0;
    if (useHost || useForceHost) {
        flags |= CL_MEM_ALLOC_HOST_PTR;
    }
    if (useForceHost) {
        if (checkDeviceForExtension(device, CL_INTEL_MEM_FORCE_HOST_MEMORY_EXTENSION_NAME)) {
            flags |= CL_MEM_FORCE_HOST_MEMORY_INTEL;
        } else {
            printf(CL_INTEL_MEM_FORCE_HOST_MEMORY_EXTENSION_NAME " is not supported!\n");
            printf("Cannot force host memory!\n");
        }
    }

    for (int i = 0; i < allocs.size(); i++) {
        auto start = std::chrono::system_clock::now();

        cl_int errorCode = CL_SUCCESS;
        cl::Buffer buf{
            context,
            flags,
            allocSize,
            nullptr,
            &errorCode};
        if (errorCode != CL_SUCCESS) {
            printf("Couldn't allocate buffer (error code %d)!\n", errorCode);
        }

        auto alloc = std::chrono::system_clock::now();

        for (int b = i; b < allocs.size(); b++) {
            allocs[b] = buf;
            kernel.setArg(b, buf);
        }

        commandQueue.enqueueNDRangeKernel(
            kernel,
            cl::NullRange,
            cl::NDRange{256});
        commandQueue.finish();

        auto end = std::chrono::system_clock::now();
        std::chrono::duration<float> alloc_time = alloc - start;
        std::chrono::duration<float> total_time = end - start;

        printf("Kernel ran successfully.\n");

        total += allocSize;
        printf("Total allocations so far: %zu bytes (%.1f GB).\n",
            total,
            total / 1024.0 / 1024.0 / 1024.0);

        printf("Elapsed time: %f seconds (alloc), %f seconds (total)\n\n",
            alloc_time.count(), total_time.count());
    }

    printf("Freeing memory...\n");

    for (int i = 0; i < allocs.size(); i++) {
        allocs[i] = nullptr;
    }

    printf("Done.\n");

    return 0;
}
