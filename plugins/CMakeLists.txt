# Bundled optional decompilation plugins (specialized for OLLVM / Mach-O ObjC+libc++).
# Loaded at runtime via `xdec decompile ... --plugin <path>`.

add_library(xdec_plugin_objc_libcxx SHARED objc_libcxx.cpp)
target_link_libraries(xdec_plugin_objc_libcxx PRIVATE
  xdec_analysis
  xdec_pass
  xdec_il
  xdec_support
  xdec_warnings
  xdec_options)
set_target_properties(xdec_plugin_objc_libcxx PROPERTIES
  PREFIX ""
  OUTPUT_NAME "objc_libcxx"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

add_library(xdec_plugin_ollvm_deobf SHARED ollvm_deobf.cpp)
target_link_libraries(xdec_plugin_ollvm_deobf PRIVATE
  xdec_analysis
  xdec_pass
  xdec_il
  xdec_support
  xdec_warnings
  xdec_options)
set_target_properties(xdec_plugin_ollvm_deobf PROPERTIES
  PREFIX ""
  OUTPUT_NAME "ollvm_deobf"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

if(XDEC_ENABLE_UNICORN)
  set(_xdec_uc_hints "")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import unicorn, os; print(os.path.dirname(unicorn.__file__))"
      OUTPUT_VARIABLE _xdec_py_unicorn_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(_xdec_py_unicorn_dir)
      list(APPEND _xdec_uc_hints "${_xdec_py_unicorn_dir}")
    endif()
  endif()

  find_path(UNICORN_INCLUDE_DIR
    NAMES unicorn/unicorn.h
    HINTS ${_xdec_uc_hints}
    PATH_SUFFIXES include)
  if(MINGW)
    find_file(UNICORN_DLL_FILE
      NAMES unicorn.dll
      HINTS ${_xdec_uc_hints}
      PATH_SUFFIXES lib bin)
    if(UNICORN_DLL_FILE)
      set(UNICORN_LIBRARY "${UNICORN_DLL_FILE}" CACHE FILEPATH "Unicorn DLL for MinGW linking" FORCE)
    endif()
  endif()
  find_library(UNICORN_LIBRARY
    NAMES unicorn libunicorn
    HINTS ${_xdec_uc_hints}
    PATH_SUFFIXES lib)
  if(UNICORN_INCLUDE_DIR AND UNICORN_LIBRARY)
    add_library(xdec_plugin_unicorn_exec SHARED unicorn_exec.cpp)
    target_include_directories(xdec_plugin_unicorn_exec PRIVATE "${UNICORN_INCLUDE_DIR}")
    target_link_libraries(xdec_plugin_unicorn_exec PRIVATE
      xdec_exec
      xdec_binary
      xdec_support
      "${UNICORN_LIBRARY}"
      xdec_warnings
      xdec_options)
    set_target_properties(xdec_plugin_unicorn_exec PROPERTIES
      PREFIX ""
      OUTPUT_NAME "unicorn_exec"
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if(WIN32)
      get_filename_component(_xdec_uc_lib_dir "${UNICORN_LIBRARY}" DIRECTORY)
      if(EXISTS "${_xdec_uc_lib_dir}/unicorn.dll")
        add_custom_command(TARGET xdec_plugin_unicorn_exec POST_BUILD
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${_xdec_uc_lib_dir}/unicorn.dll"
            "$<TARGET_FILE_DIR:xdec_plugin_unicorn_exec>/unicorn.dll"
          COMMENT "Copying unicorn.dll next to unicorn_exec plugin")
      endif()
    endif()
    message(STATUS "xdec: building optional unicorn_exec plugin (${UNICORN_LIBRARY})")
  else()
    message(WARNING "XDEC_ENABLE_UNICORN=ON but unicorn/unicorn.h or libunicorn was not found; skipping unicorn_exec plugin")
  endif()
endif()
