# @file test_cli_loud_failures.cmake
# @brief CLI integration test asserting non-zero exit and clear diagnostics on I/O failures.
# @author Volkan Kumtepeli
# @date 24 Sep 2026

cmake_minimum_required(VERSION 3.26)

# A failure must not exit 0. Drives the real dtwc_cl
# and asserts, per case, a non-zero exit AND an error that names what failed
# (the option and/or the file), so the user can act on it. Control runs on the
# same fixtures must succeed, so each failure is caused by its case alone.
#
#   checkpoint_save      --checkpoint names a regular file: rejected before the
#                        data is read, so no clustering work is lost
#   checkpoint_late      the --checkpoint directory takes files, but the save itself
#                        fails at the end: the results must already be on disk
#   results_blocked_checkpoint_kept  a result write fails (a directory occupies
#                        <name>_labels.csv): the checkpoint, saved before the
#                        results, must be on disk
#   dist_matrix_bad      --dist-matrix names a non-square CSV
#   dist_matrix_missing  --dist-matrix names a file that does not exist
#   dist_matrix_n_mismatch  --dist-matrix is 4 x 4 for six series: it used to be
#                        discarded at the first lookup and recomputed, exit 0
#   dist_matrix_empty    --dist-matrix is an empty file: it loaded nothing, exit 0
#   dist_matrix_known_pairs  (must succeed) a complete --dist-matrix under a band
#                        no warping path fits: nothing is computed, so it runs
#                        and reports the file's cost
#   dist_matrix_v1_negative  v1.0.0's -1 for a pair it never computed, read as a
#                        distance: refused, naming --not-computed; with
#                        --not-computed negative (must succeed) the fill computes
#                        the pair, and the matrix is the control run's, byte for byte
#   not_computed_alone   --not-computed without --dist-matrix: nothing to apply it to
#   max_iter_zero        --max-iter 0 ran no iteration and reported the result
#   solver_gurobi        --solver gurobi on a build without Gurobi solved with
#                        HiGHS and exited 0 (a Gurobi build must honour it)
#   silhouettes_blocked  a directory occupies <name>_silhouettes.csv
#   labels_efbig         (POSIX) a file-size limit makes writes fail with EFBIG
#                        after <name>_labels.csv was opened: the stream must be
#                        checked after closing, not only after opening
#   clusters_zero        --clusters 0: the error names -k/--n-clusters
#   k_missing            no -k: refused before the data is read (v1.0.0 exited 0
#                        having clustered nothing)
#   variant_domain       a variant parameter outside its domain is refused before
#                        the input is read: the output folder is never made
#   nan_error_strategy   --missing-strategy error on a NaN input names the series
#                        and the strategies that accept it; no result is written
#   tadpole_checkpoint   --checkpoint with tadpole, whose pairs stay in its own
#                        cache, is refused before the input is read: no
#                        checkpoint or output folder is made
foreach(required_var IN ITEMS CLI WORK_ROOT HAS_GUROBI)
    if(NOT DEFINED ${required_var} OR "${${required_var}}" STREQUAL "")
        message(FATAL_ERROR "missing required -D${required_var}=...")
    endif()
endforeach()

cmake_path(ABSOLUTE_PATH CLI NORMALIZE OUTPUT_VARIABLE cli)
if(NOT EXISTS "${cli}")
    message(FATAL_ERROR "CLI does not exist: ${cli}")
endif()

file(REMOVE_RECURSE "${WORK_ROOT}")
file(MAKE_DIRECTORY "${WORK_ROOT}")

# Integer-valued series, one CSV per series, header row + index column.
function(write_series directory count name_prefix)
    file(MAKE_DIRECTORY "${directory}")
    math(EXPR last "${count} - 1")
    foreach(s RANGE ${last})
        set(text "t,value\n")
        foreach(t RANGE 7)
            math(EXPR value "(${t} * 7 + ${s} * 13) % 11")
            string(APPEND text "${t},${value}\n")
        endforeach()
        file(WRITE "${directory}/${name_prefix}${s}.csv" "${text}")
    endforeach()
endfunction()

write_series("${WORK_ROOT}/series" 6 "s")
set(common -i "${WORK_ROOT}/series" -k 2 --skip-rows 1 --skip-cols 1
    --max-iter 2 --n-init 1 --method pam --name loud)

set(cases 0)
set(all_output "")
macro(expect_loud_failure case_name)
    cmake_parse_arguments(LOUD "" "" "NAMES;COMMAND" ${ARGN})
    execute_process(
        COMMAND ${LOUD_COMMAND}
        RESULT_VARIABLE loud_result
        OUTPUT_VARIABLE loud_stdout
        ERROR_VARIABLE loud_stderr
        ENCODING UTF-8)
    string(APPEND all_output "${loud_stdout}\n${loud_stderr}\n")
    if("${loud_result}" STREQUAL "0")
        message(FATAL_ERROR
            "${case_name}: dtwc_cl exited 0 on a failure it must report\n"
            "stdout:\n${loud_stdout}\nstderr:\n${loud_stderr}")
    endif()
    if(NOT "${loud_result}" MATCHES "^[0-9]+$")
        message(FATAL_ERROR
            "${case_name}: dtwc_cl did not exit normally (result=${loud_result})\n"
            "stdout:\n${loud_stdout}\nstderr:\n${loud_stderr}")
    endif()
    foreach(needle IN LISTS LOUD_NAMES)
        string(FIND "${loud_stderr}" "${needle}" loud_at)
        if(loud_at EQUAL -1)
            message(FATAL_ERROR
                "${case_name}: exit=${loud_result} but the error does not name "
                "'${needle}'\nstderr:\n${loud_stderr}")
        endif()
    endforeach()
    math(EXPR cases "${cases} + 1")
    message(STATUS "${case_name}: exit=${loud_result} named=${LOUD_NAMES}")
endmacro()

# Control: the fixture and flags are valid.
execute_process(
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_control"
    RESULT_VARIABLE control_result
    OUTPUT_VARIABLE control_stdout
    ERROR_VARIABLE control_stderr
    ENCODING UTF-8)
if(NOT "${control_result}" STREQUAL "0"
        OR NOT EXISTS "${WORK_ROOT}/out_control/loud_silhouettes.csv")
    message(FATAL_ERROR
        "control run failed (exit=${control_result})\n"
        "stdout:\n${control_stdout}\nstderr:\n${control_stderr}")
endif()
if(NOT "${control_stdout}" MATCHES "Series:[ \t]+6\n")
    message(FATAL_ERROR "control: the summary does not say how many series were read\n${control_stdout}")
endif()

# A checkpoint that cannot be saved. A path that is not a directory is
# refused before the data is read: nothing read, nothing clustered or written.
file(WRITE "${WORK_ROOT}/checkpoint_is_a_file" "not a directory\n")
expect_loud_failure(checkpoint_save
    NAMES "--checkpoint" "checkpoint_is_a_file"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_checkpoint"
            --checkpoint "${WORK_ROOT}/checkpoint_is_a_file")
file(GLOB early_outputs "${WORK_ROOT}/out_checkpoint/*")
if(early_outputs OR "${loud_stdout}" MATCHES "time-series data are read|=== Results")
    message(FATAL_ERROR
        "checkpoint_save: the bad --checkpoint was found only after the run "
        "(outputs: ${early_outputs})\nstdout:\n${loud_stdout}")
endif()

# A save that fails only at the end must leave every result artefact on disk. The
# temporary's name is each run's own, so the save is failed at the rename (Windows:
# the checkpoint of an earlier run made read-only) or at the temporary (elsewhere:
# a name whose temporary passes the 255 bytes of a file name, which the names of
# the checkpoint and the result files do not).
if(CMAKE_HOST_WIN32)
    set(late_name loud)
else()
    string(REPEAT "n" 232 late_name)
endif()
set(late_run "${cli}" -i "${WORK_ROOT}/series" -k 2 --skip-rows 1 --skip-cols 1
    --max-iter 2 --n-init 1 --method pam --name ${late_name}
    --checkpoint "${WORK_ROOT}/checkpoint_late")
if(CMAKE_HOST_WIN32)
    execute_process(COMMAND ${late_run} -o "${WORK_ROOT}/out_late_seed" RESULT_VARIABLE seed_result)
    if(NOT "${seed_result}" STREQUAL "0")
        message(FATAL_ERROR "checkpoint_late: the run that writes the checkpoint failed (${seed_result})")
    endif()
    file(CHMOD "${WORK_ROOT}/checkpoint_late/loud.dtwm" FILE_PERMISSIONS OWNER_READ)
endif()
set(result_files ${late_name}_labels.csv ${late_name}_medoids.csv ${late_name}_distance_matrix.csv
    ${late_name}_silhouettes.csv)
expect_loud_failure(checkpoint_late
    NAMES "--checkpoint" "checkpoint_late"
    COMMAND ${late_run} -o "${WORK_ROOT}/out_late")
if(CMAKE_HOST_WIN32)
    file(CHMOD "${WORK_ROOT}/checkpoint_late/loud.dtwm" FILE_PERMISSIONS OWNER_READ OWNER_WRITE)
endif()
foreach(result_file IN LISTS result_files)
    if(NOT EXISTS "${WORK_ROOT}/out_late/${result_file}")
        message(FATAL_ERROR
            "checkpoint_late: ${result_file} was not written before the failing "
            "checkpoint save")
    endif()
endforeach()

# The converse: a result write that fails (a directory occupies the labels
# file) must not lose the distance checkpoint, which is saved before the results.
file(MAKE_DIRECTORY "${WORK_ROOT}/out_blocked/loud_labels.csv")
expect_loud_failure(results_blocked_checkpoint_kept
    NAMES "loud_labels.csv"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_blocked"
            --checkpoint "${WORK_ROOT}/checkpoint_kept")
# The checkpoint of the 6 series: a 64-byte header and 21 packed doubles.
set(kept_size 0)
if(EXISTS "${WORK_ROOT}/checkpoint_kept/loud.dtwm")
    file(SIZE "${WORK_ROOT}/checkpoint_kept/loud.dtwm" kept_size)
endif()
if(NOT kept_size EQUAL 232)
    message(FATAL_ERROR
        "results_blocked_checkpoint_kept: the failing result write lost the "
        "distance checkpoint\nstderr:\n${loud_stderr}")
endif()

# A precomputed matrix that cannot be loaded.
file(WRITE "${WORK_ROOT}/not_square.csv" "0,1\n1,0,5\n")
expect_loud_failure(dist_matrix_bad
    NAMES "--dist-matrix" "not_square.csv"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_bad"
            --dist-matrix "${WORK_ROOT}/not_square.csv")
expect_loud_failure(dist_matrix_missing
    NAMES "--dist-matrix" "no_such_matrix.csv"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_missing"
            --dist-matrix "${WORK_ROOT}/no_such_matrix.csv")

# A matrix of another size describes other series, and an empty file
# holds none; both used to be accepted and every distance recomputed.
file(WRITE "${WORK_ROOT}/wrong_n.csv" "0,1,2,3\n1,0,1,2\n2,1,0,1\n3,2,1,0\n")
expect_loud_failure(dist_matrix_n_mismatch
    NAMES "--dist-matrix" "wrong_n.csv" "has 4 rows" "holds 6 series"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_n"
            --dist-matrix "${WORK_ROOT}/wrong_n.csv")
file(WRITE "${WORK_ROOT}/empty_matrix.csv" "")
expect_loud_failure(dist_matrix_empty
    NAMES "--dist-matrix" "empty_matrix.csv" "has 0 rows"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_empty"
            --dist-matrix "${WORK_ROOT}/empty_matrix.csv")

# The converse: a matrix that holds every pair computes nothing, so a band no
# warping path fits (lengths 4, 10, 5, 10 under --band 2) is no reason to fail.
# The file's distances give cost 1 + 2 = 3 for k = 2; DTW on these series would not.
file(MAKE_DIRECTORY "${WORK_ROOT}/series_known")
foreach(spec IN ITEMS "a:4" "b:10" "c:5" "d:10")
    string(REPLACE ":" ";" spec "${spec}")
    list(GET spec 0 known_name)
    list(GET spec 1 known_length)
    math(EXPR known_last "${known_length} - 1")
    set(text "t,value\n")
    foreach(t RANGE ${known_last})
        math(EXPR value "(${t} * 5 + ${known_length}) % 7")
        string(APPEND text "${t},${value}\n")
    endforeach()
    file(WRITE "${WORK_ROOT}/series_known/${known_name}.csv" "${text}")
endforeach()
file(WRITE "${WORK_ROOT}/known.csv" "0,1,9,9\n1,0,9,9\n9,9,0,2\n9,9,2,0\n")
execute_process(
    COMMAND "${cli}" -i "${WORK_ROOT}/series_known" -k 2 --skip-rows 1
            --skip-cols 1 --band 2 --max-iter 5 --n-init 1 --method pam
            --name known -o "${WORK_ROOT}/out_known"
            --dist-matrix "${WORK_ROOT}/known.csv"
    RESULT_VARIABLE known_result
    OUTPUT_VARIABLE known_stdout
    ERROR_VARIABLE known_stderr
    ENCODING UTF-8)
string(APPEND all_output "${known_stdout}\n${known_stderr}\n")
if(NOT "${known_result}" STREQUAL "0"
        OR NOT "${known_stdout}" MATCHES "Total cost: 3[\r\n]")
    message(FATAL_ERROR
        "dist_matrix_known_pairs: exit=${known_result}; a complete --dist-matrix "
        "must be used under an infeasible band, with the file's cost 3\n"
        "stdout:\n${known_stdout}\nstderr:\n${known_stderr}")
endif()
math(EXPR cases "${cases} + 1")
message(STATUS "dist_matrix_known_pairs: exit=0 cost=3 (from the file)")

# A v1.0.0 file: the control run's matrix with pair 0-1 as v1.0.0 left a pair it
# never computed, -1. The control matrix is the oracle for the computed pair.
file(READ "${WORK_ROOT}/out_control/loud_distance_matrix.csv" control_matrix)
file(STRINGS "${WORK_ROOT}/out_control/loud_distance_matrix.csv" v1_rows)
list(GET v1_rows 0 v1_row0)
list(GET v1_rows 1 v1_row1)
# Each pattern spans the whole row, so it matches once.
string(REGEX REPLACE "^([^,]*),[^,]*,(.*)$" "\\1,-1,\\2" v1_row0 "${v1_row0}")
string(REGEX REPLACE "^[^,]*,(.*)$" "-1,\\1" v1_row1 "${v1_row1}")
list(REMOVE_AT v1_rows 0 1)
string(JOIN "\n" v1_text "${v1_row0}" "${v1_row1}" ${v1_rows})
file(WRITE "${WORK_ROOT}/v1_matrix.csv" "${v1_text}\n")
expect_loud_failure(dist_matrix_v1_negative
    NAMES "--dist-matrix" "v1_matrix.csv" "series 0 and 1 is -1" "--not-computed negative"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_v1"
            --dist-matrix "${WORK_ROOT}/v1_matrix.csv")
execute_process(
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_dm_v1_read"
            --dist-matrix "${WORK_ROOT}/v1_matrix.csv" --not-computed negative
    RESULT_VARIABLE v1_result
    OUTPUT_VARIABLE v1_stdout
    ERROR_VARIABLE v1_stderr
    ENCODING UTF-8)
string(APPEND all_output "${v1_stdout}\n${v1_stderr}\n")
set(v1_matrix "")
if(EXISTS "${WORK_ROOT}/out_dm_v1_read/loud_distance_matrix.csv")
    file(READ "${WORK_ROOT}/out_dm_v1_read/loud_distance_matrix.csv" v1_matrix)
endif()
if(NOT "${v1_result}" STREQUAL "0" OR NOT "${v1_matrix}" STREQUAL "${control_matrix}")
    message(FATAL_ERROR
        "dist_matrix_v1_negative: exit=${v1_result}; with --not-computed negative the -1 pair "
        "must be computed and the matrix be the control run's\nmatrix:\n${v1_matrix}\n"
        "control:\n${control_matrix}\nstderr:\n${v1_stderr}")
endif()
math(EXPR cases "${cases} + 1")
message(STATUS "dist_matrix_v1_negative: --not-computed negative exit=0, the control matrix")
expect_loud_failure(not_computed_alone
    NAMES "--not-computed" "--dist-matrix"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_not_computed" --not-computed negative)

# No -k: v1.0.0 printed "Error processing input" for its missing --Nc and exited 0
# having clustered nothing; there is no default number of clusters to guess.
expect_loud_failure(k_missing
    NAMES "-k/--n-clusters, the number of clusters, is required"
    COMMAND "${cli}" -i "${WORK_ROOT}/series" --skip-rows 1 --skip-cols 1 --name loud
            -o "${WORK_ROOT}/out_k_missing")
if(EXISTS "${WORK_ROOT}/out_k_missing")
    message(FATAL_ERROR "k_missing: the refused run made its output folder")
endif()

# No iteration is no clustering. `common` already holds --max-iter.
expect_loud_failure(max_iter_zero
    NAMES "--max-iter"
    COMMAND "${cli}" -i "${WORK_ROOT}/series" -k 2 --skip-rows 1 --skip-cols 1
            --max-iter 0 --n-init 1 --method pam --name loud
            -o "${WORK_ROOT}/out_max_iter")

# TADPole keeps the pairs it computes in its own cache, so a checkpoint would
# hold none of them: refused before the input (which does not exist) is read.
expect_loud_failure(tadpole_checkpoint
    NAMES "--checkpoint" "tadpole" "--dist-matrix"
    COMMAND "${cli}" -i "${WORK_ROOT}/no_such_input" -k 2 --method tadpole --name loud
            -o "${WORK_ROOT}/out_tadpole" --checkpoint "${WORK_ROOT}/ckpt_tadpole")
if(EXISTS "${WORK_ROOT}/out_tadpole" OR EXISTS "${WORK_ROOT}/ckpt_tadpole")
    message(FATAL_ERROR "tadpole_checkpoint: the refused run made its output or checkpoint folder")
endif()

# The domain check comes before any data or file effect: the input does not
# exist, and the output folder must not appear.
expect_loud_failure(variant_domain
    NAMES "ADTW penalty must be finite and non-negative"
    COMMAND "${cli}" -i "${WORK_ROOT}/no_such_input" -k 1 --variant adtw
            --adtw-penalty -1 --name loud -o "${WORK_ROOT}/out_domain")
if(EXISTS "${WORK_ROOT}/out_domain")
    message(FATAL_ERROR "variant_domain: the refused run made its output folder")
endif()

# The Error strategy refuses a NaN by name, before any clustering.
file(WRITE "${WORK_ROOT}/nan_series.tsv" "0\t0\tnan\n0\t0\t0\n0\t0\t0\n")
expect_loud_failure(nan_error_strategy
    NAMES "series '1' (index 0)[2] is NaN" "ZeroCost, AROW or Interpolate"
    COMMAND "${cli}" -i "${WORK_ROOT}/nan_series.tsv" -k 1 --method pam --max-iter 1
            --missing-strategy error --name loud -o "${WORK_ROOT}/out_nan")
if(EXISTS "${WORK_ROOT}/out_nan/loud_labels.csv")
    message(FATAL_ERROR "nan_error_strategy: a result was written for refused input")
endif()

# --solver gurobi must not solve with HiGHS. A build without Gurobi fails
# naming the flag and the fix; a build with it (HAS_GUROBI, from the configure)
# runs. Exit 0 alone cannot tell them apart: the fallback prints nothing.
execute_process(
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_solver" --solver gurobi
    RESULT_VARIABLE solver_result
    OUTPUT_VARIABLE solver_stdout
    ERROR_VARIABLE solver_stderr
    ENCODING UTF-8)
string(APPEND all_output "${solver_stdout}\n${solver_stderr}\n")
if(HAS_GUROBI)
    if(NOT "${solver_result}" STREQUAL "0")
        message(FATAL_ERROR
            "solver_gurobi: a build with Gurobi exited ${solver_result}\n"
            "stdout:\n${solver_stdout}\nstderr:\n${solver_stderr}")
    endif()
    set(solver_case "gurobi_built")
elseif("${solver_result}" STREQUAL "0")
    message(FATAL_ERROR
        "solver_gurobi: a build without Gurobi exited 0, so HiGHS solved in its place\n"
        "stdout:\n${solver_stdout}\nstderr:\n${solver_stderr}")
else()
    if(NOT "${solver_result}" MATCHES "^[0-9]+$")
        message(FATAL_ERROR
            "solver_gurobi: dtwc_cl did not exit normally (result=${solver_result})\n"
            "stderr:\n${solver_stderr}")
    endif()
    foreach(needle IN ITEMS "--solver gurobi" "without Gurobi" "--solver highs")
        string(FIND "${solver_stderr}" "${needle}" solver_at)
        if(solver_at EQUAL -1)
            message(FATAL_ERROR
                "solver_gurobi: exit=${solver_result} but the error does not name "
                "'${needle}'\nstderr:\n${solver_stderr}")
        endif()
    endforeach()
    set(solver_case "loud")
endif()
math(EXPR cases "${cases} + 1")
message(STATUS "solver_gurobi: exit=${solver_result} (${solver_case})")

# An output artefact that cannot be written is an error, not a warning.
file(MAKE_DIRECTORY "${WORK_ROOT}/out_silhouettes/loud_silhouettes.csv")
expect_loud_failure(silhouettes_blocked
    NAMES "loud_silhouettes.csv"
    COMMAND "${cli}" ${common} -o "${WORK_ROOT}/out_silhouettes")

# A write that fails after the file was opened (full disk, quota). Under
# `ulimit -f 32` (16 KiB with 512-byte POSIX blocks, 32 KiB with 1024-byte) a
# write past the limit fails with EFBIG while still letting LLVM libomp's
# startup shm_open+ftruncate(4096) succeed; SIGXFSZ is ignored so the write
# returns an error instead of killing the process. The labels are the first
# artefact written and must exceed 40 KiB, checked on a control run.
# The shell script uses newlines, not semicolons: a CMake list would split it.
set(efbig "unavailable")
if(NOT WIN32)
    string(REPEAT "x" 180 pad)
    write_series("${WORK_ROOT}/series_long" 250 "${pad}_")
    set(common_long -i "${WORK_ROOT}/series_long" -k 2 --skip-rows 1 --skip-cols 1
        --max-iter 2 --n-init 1 --method pam --name loud)
    execute_process(
        COMMAND "${cli}" ${common_long} -o "${WORK_ROOT}/out_long_control"
        RESULT_VARIABLE long_result
        OUTPUT_VARIABLE long_stdout
        ERROR_VARIABLE long_stderr
        ENCODING UTF-8)
    if(NOT "${long_result}" STREQUAL "0")
        message(FATAL_ERROR
            "long-name control run failed (exit=${long_result})\n"
            "stdout:\n${long_stdout}\nstderr:\n${long_stderr}")
    endif()
    file(SIZE "${WORK_ROOT}/out_long_control/loud_labels.csv" labels_size)
    if(NOT labels_size GREATER 40960)
        message(FATAL_ERROR
            "EFBIG fixture drifted: labels.csv=${labels_size} bytes (must be > 40960)")
    endif()
    file(MAKE_DIRECTORY "${WORK_ROOT}/out_efbig")
    expect_loud_failure(labels_efbig
        NAMES "loud_labels.csv"
        COMMAND /bin/sh -c "trap '' XFSZ\nulimit -f 32\nexec \"$0\" \"$@\""
                "${cli}" ${common_long} -o "${WORK_ROOT}/out_efbig")
    set(efbig "ran")
endif()

# The post-parse -k check names the canonical flag, not the deprecated one.
execute_process(
    COMMAND "${cli}" -i "${WORK_ROOT}/series" --clusters 0 --skip-rows 1
            --skip-cols 1 -o "${WORK_ROOT}/out_k" --name loud
    RESULT_VARIABLE k_result
    OUTPUT_VARIABLE k_stdout
    ERROR_VARIABLE k_stderr
    ENCODING UTF-8)
if("${k_result}" STREQUAL "0" OR NOT "${k_stderr}" MATCHES "Error: [^\n]*--n-clusters")
    message(FATAL_ERROR
        "clusters_zero: exit=${k_result}; the error line must name --n-clusters\n"
        "stderr:\n${k_stderr}")
endif()
math(EXPR cases "${cases} + 1")

string(REGEX MATCH "[Ss][Kk][Ii][Pp]([Pp]|[ :])" skip_match
    "${all_output}${k_stdout}${k_stderr}")
if(skip_match)
    message(FATAL_ERROR "dtwc_cl emitted skip text:\n${all_output}")
endif()

set(expected 19)
if(efbig STREQUAL "ran")
    set(expected 20)
endif()
message(STATUS
    "CLI_LOUD_FAILURES subject=real_dtwc_cl cases=${cases}/${expected} "
    "efbig=${efbig} skips=0")
