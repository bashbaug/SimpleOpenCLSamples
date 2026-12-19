/*
// Copyright (c) 2026 Ben Ashbaugh
//
// SPDX-License-Identifier: MIT
*/

#include <stdio.h>
#include <vector>
#include <popl/popl.hpp>

#include <CL/opencl.hpp>

#include "util.hpp"

#if defined(cl_khr_cooperative_matrix)

const char* CooperativeMatrixComponentTypeToString(cl_device_cooperative_matrix_component_type_khr type)
{
    switch(type) {
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP16_KHR:      return "FP16";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP32_KHR:      return "FP32";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_FP64_KHR:      return "FP64";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT8_KHR:     return "SINT8";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT16_KHR:    return "SINT16";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT32_KHR:    return "SINT32";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_SINT64_KHR:    return "SINT64";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT8_KHR:     return "UINT8";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT16_KHR:    return "UINT16";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT32_KHR:    return "UINT32";
    case CL_DEVICE_COOPERATIVE_MATRIX_COMPONENT_TYPE_UINT64_KHR:    return "UINT64";
    default: break;
    }

    return "UNKNOWN!";
}

void PrintCooperativeMatrixVariant(const cl_device_cooperative_matrix_variant_khr& variant)
{
    printf("\tM=%u x N=%u x K=%u, A=%s, B=%s, C=%s, Result=%s, Sat=%s\n",
        variant.m_size,
        variant.n_size,
        variant.k_size,
        CooperativeMatrixComponentTypeToString(variant.a_type),
        CooperativeMatrixComponentTypeToString(variant.b_type),
        CooperativeMatrixComponentTypeToString(variant.c_type),
        CooperativeMatrixComponentTypeToString(variant.result_type),
        variant.saturating_accumulation == CL_TRUE ? "Y" : "N");
}

int main(int argc, char** argv)
{
    bool verbose = false;
    int platformIndex = 0;
    int deviceIndex = 0;

    {
        popl::OptionParser op("Supported Options");
        op.add<popl::Switch, popl::Attribute::advanced>("v", "verbose", "Verbose Output", &verbose);
        op.add<popl::Value<int>>("p", "platform", "Platform Index", platformIndex, &platformIndex);
        op.add<popl::Value<int>>("d", "device", "Device Index", deviceIndex, &deviceIndex);

        bool printUsage = false;
        try {
            op.parse(argc, argv);
        } catch (std::exception& e) {
            fprintf(stderr, "Error: %s\n\n", e.what());
            printUsage = true;
        }

        if (printUsage || !op.unknown_options().empty() || !op.non_option_args().empty()) {
            fprintf(stderr,
                "Usage: enumcoopmat [options]\n"
                "%s", op.help().c_str());
            return -1;
        }
    }

    cl::Device device;
    if (!setupDevice(device, platformIndex, deviceIndex, verbose)) {
        return -1;
    }

    printf("Supports " CL_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "?: %s\n",
        checkDeviceForExtension(device, CL_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ? "Yes" : "No");
    printf("For CL_DEVICE_COOPERATIVE_MATRIX_DEFAULT_SUB_GROUP_VARIANTS_KHR:\n");

    auto defaultVariants = device.getCooperativeMatrixInfo<
        CL_DEVICE_COOPERATIVE_MATRIX_DEFAULT_SUB_GROUP_VARIANTS_KHR>();
    for (const auto& variant : defaultVariants) {
        PrintCooperativeMatrixVariant(variant);
    }

    if (checkDeviceForExtension(device, CL_INTEL_REQUIRED_SUBGROUP_SIZE_EXTENSION_NAME)) {
        auto sgSizes = device.getInfo<CL_DEVICE_SUB_GROUP_SIZES_INTEL>();
        for (auto sgSize : sgSizes) {
            printf("For CL_DEVICE_COOPERATIVE_MATRIX_SUB_GROUP_VARIANTS_KHR (%u):\n", sgSize);

            auto sgVariants = device.getCooperativeMatrixInfo<
                CL_DEVICE_COOPERATIVE_MATRIX_SUB_GROUP_VARIANTS_KHR>(sgSize);
            for (const auto& variant : sgVariants) {
                PrintCooperativeMatrixVariant(variant);
            }
        }
    }

    printf( "Done.\n" );

    return 0;
}

#else

#pragma message("enumcoopmat: Support for cl_khr_cooperative_matrix not found.  Please update your OpenCL headers.")

int main()
{
    printf("enumcoopmat: Support for cl_khr_cooperative_matrix not found.  Please update your OpenCL headers.\n");
    return 0;
};

#endif
