/*
// Copyright (c) 2026 Ben Ashbaugh
//
// SPDX-License-Identifier: MIT
*/

#include <popl/popl.hpp>

#include <CL/opencl.hpp>

#include "util.hpp"

int main(int argc, char** argv)
{
    bool verbose = false;
    int platformIndex = 0;
    int deviceIndex = 0;
    cl_uint alignment = 0;

    {
        popl::OptionParser op("Supported Options");
        op.add<popl::Switch, popl::Attribute::advanced>("v", "verbose", "Verbose Output", &verbose);
        op.add<popl::Value<int>>("p", "platform", "Platform Index", platformIndex, &platformIndex);
        op.add<popl::Value<int>>("d", "device", "Device Index", deviceIndex, &deviceIndex);
        op.add<popl::Value<cl_uint>>("a", "alignment", "Required SVM Pointer Alignment", alignment, &alignment);

        bool printUsage = false;
        try {
            op.parse(argc, argv);
        } catch (std::exception& e) {
            fprintf(stderr, "Error: %s\n\n", e.what());
            printUsage = true;
        }

        if (printUsage || !op.unknown_options().empty() || !op.non_option_args().empty()) {
            fprintf(stderr,
                "Usage: svmalignment [options]\n"
                "%s", op.help().c_str());
            return -1;
        }
    }

    cl::Device device;
    if (!setupDevice(device, platformIndex, deviceIndex, verbose)) {
        return -1;
    }

    cl_device_svm_capabilities svmcaps = device.getInfo<CL_DEVICE_SVM_CAPABILITIES>();
    if( svmcaps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER ) {
        printf("Device supports CL_DEVICE_SVM_COARSE_GRAIN_BUFFER.\n");
    } else {
        printf("Device does not support CL_DEVICE_SVM_COARSE_GRAIN_BUFFER, exiting.\n");
        return -1;
    }

    cl::Context context{device};

    constexpr size_t sz = 1024;

    printf("\nSVM: Trying to allocate %zu bytes aligned to %u bytes...\n", sz, alignment);
    void* ptr = clSVMAlloc(
        context(),
        CL_MEM_READ_WRITE,
        sz,
        alignment );

    printf("SVM: After allocation: ptr = %p\n", ptr);

    printf("SVM: Freeing pointer and exiting...\n");
    clSVMFree(
        context(),
        ptr );

    printf("\nUSM: Trying to allocate %zu bytes aligned to %u bytes...\n", sz, alignment);
    cl_int errorCode = CL_SUCCESS;
    ptr = clDeviceMemAllocINTEL(
        context(),
        device(),
        nullptr,
        sz,
        alignment,
        &errorCode );

    printf("USM: After allocation: ptr = %p, error code = %d\n", ptr, errorCode);

    printf("USM: Freeing pointer and exiting...\n");
    clMemBlockingFreeINTEL(
        context(),
        ptr );

    printf("\nDone.\n");
    return 0;
}
