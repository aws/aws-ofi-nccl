# -*- Autoconf -*-
#
# Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
#
# See LICENSE.txt for license information
#

# Check for --enable-profiling flag in configure.
#
# This configure option is used to enable profiling of the OFI plugin.
#
# With this option enabled, all OFI_PROF_XXX() macros are enabled, and profiling callbacks will be
# emitted when a profiler library is found and loaded successfully.
#
# See include/nccl_ofi_profiling.h for the profiler API.
#
AC_DEFUN([CHECK_ENABLE_PROFILING],[
  AC_ARG_ENABLE([profiling],
     [AS_HELP_STRING([--enable-profiling],
         [Enable profiling via dynamically loaded user plugin. (default: Disabled)])])

  AS_IF([test "${enable_profiling}" = "yes"], [profiling_define=1], [profiling_define=0])
  AC_DEFINE_UNQUOTED([HAVE_PROFILING], [${profiling_define}], [Defined to 1 if profiling is enabled, 0 otherwise])

  # Profiling keeps the active NCCL communicator ID in a thread-local variable that is read on
  # the data path. The plugin is dlopen()ed, so it uses the general-dynamic TLS model, which
  # calls __tls_get_addr on each access. TLS descriptors (x86-64 only; the default on aarch64)
  # make that access close to a plain load while still working with dlopen().
  AS_IF([test "${enable_profiling}" = "yes"],
        [AX_CHECK_COMPILE_FLAG([-mtls-dialect=gnu2],
                               [CXXFLAGS="${CXXFLAGS} -mtls-dialect=gnu2"],
                               [],
                               [-Werror],
                               [AC_LANG_PROGRAM([[__thread unsigned long tls_var;]],
                                                [[return (int)tls_var;]])])])])

