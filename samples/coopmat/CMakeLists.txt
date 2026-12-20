# Copyright (c) 2026 Ben Ashbaugh
#
# SPDX-License-Identifier: MIT

set(BUILD_COOPMAT_SAMPLES TRUE)
if(NOT TARGET OpenCLExt)
    message(STATUS "Skipping Cooperative Matrix Samples - OpenCL Extension Loader is not found.")
    set(BUILD_COOPMAT_SAMPLES FALSE)
endif()

if(BUILD_COOPMAT_SAMPLES)
    add_subdirectory( 00_enumcoopmat )
endif()
