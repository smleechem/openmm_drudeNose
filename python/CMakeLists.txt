set(WRAP_FILE "${CMAKE_CURRENT_BINARY_DIR}/DrudeTGNHPluginWrapper.cpp")
set(PY_FILE "${CMAKE_CURRENT_BINARY_DIR}/drudetgnhplugin.py")
add_custom_command(OUTPUT "${WRAP_FILE}" "${PY_FILE}"
  COMMAND "${SWIG_EXECUTABLE}" -python -c++ -I${OPENMM_DIR}/include -outdir "${CMAKE_CURRENT_BINARY_DIR}" -o "${WRAP_FILE}" "${CMAKE_CURRENT_SOURCE_DIR}/drudetgnhplugin.i"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/drudetgnhplugin.i" "${OPENMM_DIR}/include/swig/OpenMMSwigHeaders.i"
  VERBATIM)
Python3_add_library(_drudetgnhplugin MODULE WITH_SOABI "${WRAP_FILE}")
target_link_libraries(_drudetgnhplugin PRIVATE OpenMMDrudeTGNH OpenMM)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_path('platlib'))" OUTPUT_VARIABLE PY_SITE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(DRUDETGNH_PYTHON_SITE "${PY_SITE}" CACHE PATH "Python package install location")
install(TARGETS _drudetgnhplugin LIBRARY DESTINATION "${DRUDETGNH_PYTHON_SITE}")
install(FILES "${PY_FILE}" DESTINATION "${DRUDETGNH_PYTHON_SITE}")
