# Copyright (c) 2026 Ben Ashbaugh
#
# SPDX-License-Identifier: MIT

add_opencl_sample(
    TEST
    NUMBER 00
    TARGET enumcoopmat
    VERSION 120
    SOURCES main.cpp
    LIBS OpenCLExt)
