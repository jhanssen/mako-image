# ctest -L cpu: no GPU and no model (what CI runs); -L image: the models against their references.
add_executable(safetensors_test safetensors_test.cpp)
target_link_libraries(safetensors_test PRIVATE mako_safetensors)
add_test(NAME safetensors COMMAND safetensors_test "${MAKO_QWEN_IMAGE}")
set_tests_properties(safetensors PROPERTIES LABELS image SKIP_RETURN_CODE 77)
# Krea 2 against the reference pipeline's tensors (MAKO_KREA2_REF).
add_executable(krea_ref_test krea_ref_test.cpp)
target_link_libraries(krea_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens text dit vae pipeline)
    add_test(NAME krea_${m} COMMAND krea_ref_test "${MAKO_KREA2}" "${MAKO_KREA2_TRANSFORMER}" "${MAKO_KREA2_REF}" ${m})
    set_tests_properties(krea_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
# Anima against the reference implementation's tensors (MAKO_ANIMA_REF).
add_executable(anima_ref_test anima_ref_test.cpp)
target_link_libraries(anima_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens text adapter dit vae pipeline)
    add_test(NAME anima_${m} COMMAND anima_ref_test "${MAKO_ANIMA}" "${MAKO_ANIMA_TRANSFORMER}" "${MAKO_ANIMA_REF}" ${m})
    set_tests_properties(anima_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
# The unigram tokenizer (T5's) against the reference tokenizer's ids (MAKO_T5_TOKENIZER: its tokenizer.json).
add_executable(unigram_test unigram_test.cpp)
target_link_libraries(unigram_test PRIVATE mako_text glaze_headers)
target_compile_definitions(unigram_test PRIVATE MAKO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME unigram COMMAND unigram_test "${MAKO_T5_TOKENIZER}")
set_tests_properties(unigram PROPERTIES LABELS image SKIP_RETURN_CODE 77)
# MOSS-Image against the reference pipeline's tensors (MAKO_MOSS_REF).
add_executable(moss_ref_test moss_ref_test.cpp)
target_link_libraries(moss_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens text dit vae encode pipeline lora)
    add_test(NAME moss_${m} COMMAND moss_ref_test "${MAKO_MOSS}" "${MAKO_MOSS_REF}" ${m})
    set_tests_properties(moss_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
# Qwen-Image 2.1 against the reference pipeline's tensors (MAKO_QWEN_IMAGE_REF).
add_executable(image_ref_test image_ref_test.cpp)
target_link_libraries(image_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens text dit vae pipeline)
    add_test(NAME image_${m} COMMAND image_ref_test "${MAKO_QWEN_IMAGE}" "${MAKO_QWEN_IMAGE_REF}" ${m})
    set_tests_properties(image_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME image_edit COMMAND image_ref_test "${MAKO_QWEN_IMAGE}" "${MAKO_QWEN_IMAGE_EDIT_REF}" edit)
set_tests_properties(image_edit PROPERTIES LABELS image SKIP_RETURN_CODE 77)
# SDXL against the reference implementation's tensors (MAKO_SDXL_REF).
add_executable(sdxl_ref_test sdxl_ref_test.cpp)
target_link_libraries(sdxl_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens text unet vae pipeline)
    add_test(NAME sdxl_${m} COMMAND sdxl_ref_test "${MAKO_SDXL}" "${MAKO_SDXL_REF}" ${m})
    set_tests_properties(sdxl_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME sdxl_lora COMMAND sdxl_ref_test "${MAKO_SDXL}" "${MAKO_SDXL_REF}" lora "${MAKO_SDXL_LORA}")
set_tests_properties(sdxl_lora PROPERTIES LABELS image SKIP_RETURN_CODE 77)

# MiniMax-H3-Image against the reference pipeline's tensors (MAKO_H3_IMAGE_REF, tools/dump_h3_image_ref.py); the
# transformer as the directory holds it, and the ComfyUI repack's pruned one (MAKO_H3_IMAGE_PRUNED) where given.
add_executable(h3_image_ref_test h3_image_ref_test.cpp)
target_link_libraries(h3_image_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens schedule text dit pipeline vae encode edit_text edit steps)
    add_test(NAME h3_image_${m} COMMAND h3_image_ref_test "${MAKO_H3_IMAGE}" "${MAKO_H3_IMAGE_REF}" ${m})
    set_tests_properties(h3_image_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()
foreach(m dit pipeline edit steps)
    add_test(NAME h3_image_pruned_${m} COMMAND h3_image_ref_test "${MAKO_H3_IMAGE}" "${MAKO_H3_IMAGE_REF}" ${m} "${MAKO_H3_IMAGE_PRUNED}")
    set_tests_properties(h3_image_pruned_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()

# Ideogram 4.6 against the release's own code (MAKO_IDEOGRAM_REF, tools/dump_ideogram_ref.py and
# tools/dump_ideogram_magic_ref.py).
add_executable(ideogram_ref_test ideogram_ref_test.cpp)
target_link_libraries(ideogram_ref_test PRIVATE mako_imagegen mako_text glaze_headers)
foreach(m tokens schedule text dit pipeline refs edit resize snapback size magic)
    add_test(NAME ideogram_${m} COMMAND ideogram_ref_test "${MAKO_IDEOGRAM}" "${MAKO_IDEOGRAM_REF}" ${m})
    set_tests_properties(ideogram_${m} PROPERTIES LABELS image SKIP_RETURN_CODE 77)
endforeach()

# ESRGAN upscalers against PyTorch's outputs (MAKO_ESRGAN_REF, a directory a model; the models in MAKO_UPSCALERS).
add_executable(esrgan_test esrgan_test.cpp)
target_link_libraries(esrgan_test PRIVATE mako_imagegen glaze_headers)
add_test(NAME esrgan COMMAND esrgan_test "${MAKO_UPSCALERS}" "${MAKO_ESRGAN_REF}")
set_tests_properties(esrgan PROPERTIES LABELS image SKIP_RETURN_CODE 77)

# Ideogram 4.6's caption check against the release's verifier (tools/gen_ideogram_captions.py).
add_executable(caption_test caption_test.cpp)
target_link_libraries(caption_test PRIVATE mako_imagegen glaze_headers)
add_test(NAME ideogram_caption COMMAND caption_test "${CMAKE_CURRENT_SOURCE_DIR}/data/ideogram_captions.json")
set_tests_properties(ideogram_caption PROPERTIES LABELS cpu)
# Ideogram 4.6's magic prompt responses and sampling against the release's (tools/gen_magic_parse.py).
add_executable(magic_test magic_test.cpp)
target_link_libraries(magic_test PRIVATE mako_imagegen glaze_headers)
add_test(NAME ideogram_magic_parse COMMAND magic_test "${CMAKE_CURRENT_SOURCE_DIR}/data/magic_parse.json")
set_tests_properties(ideogram_magic_parse PROPERTIES LABELS cpu)

# Pictures decoded with their transparency dropped, against PIL's RGB (tools/gen_rgb_decode.py).
add_executable(decode_test decode_test.cpp)
target_link_libraries(decode_test PRIVATE mako_imagegen glaze_headers)
add_test(NAME decode_rgb COMMAND decode_test "${CMAKE_CURRENT_SOURCE_DIR}/data/rgb_decode")
set_tests_properties(decode_rgb PROPERTIES LABELS cpu)

# The HTTP server's checks and errors, without a model.
add_executable(image_server_test image_server_test.cpp)
target_link_libraries(image_server_test PRIVATE mako_image_server httplib_headers)
add_test(NAME image_server COMMAND image_server_test)
# Model directories, mako.json and LoRAs (made-up files).
add_executable(image_models_test image_models_test.cpp)
target_link_libraries(image_models_test PRIVATE mako_image_server glaze_headers)
add_test(NAME image_models COMMAND image_models_test)
set_tests_properties(image_server image_models PROPERTIES LABELS cpu)
# The ER-SDE sampler over a made-up model against the reference sampler's numbers.
add_executable(er_sde_test er_sde_test.cpp ${PROJECT_SOURCE_DIR}/src/image/er_sde.cpp)
target_include_directories(er_sde_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_test(NAME er_sde COMMAND er_sde_test)
set_tests_properties(er_sde PROPERTIES LABELS cpu)
