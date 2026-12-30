#!/usr/bin/env bash
# Keep the same container across Actions steps without the runner's unconditional pull.
set -euo pipefail

start_container() {
    local image=ubuntu:24.04 pull=missing inspection
    local sunsim=${TILELANG_CI_ENABLE_SUNSIM:-false}
    if [[ "$sunsim" == true ]]; then
        # Runners sharing the same labels may have different local images.
        if inspection=$(docker image inspect --format '{{.Id}}' -- "$SUNSIM_IMAGE" 2>&1); then
            image=$SUNSIM_IMAGE
            pull=never
        elif [[ "$inspection" == *"No such image:"* || "$inspection" == *"No such object:"* ]]; then
            sunsim=false
            echo "::warning::Local image $SUNSIM_IMAGE is missing on this runner. Using $image and skipping A4E sunsim tests."
        else
            printf '%s\n' "$inspection" >&2
            return 1
        fi
    elif [[ "$sunsim" != false ]]; then
        echo "::error::TILELANG_CI_ENABLE_SUNSIM must be true or false."
        return 1
    fi

    SUNMMIO_JOB=$(mktemp -d "${RUNNER_TEMP}/sunmmio.XXXXXXXX")
    touch "$SUNMMIO_JOB/env"
    # Only mount this job's private scratch directory, never the runner's full temp tree.
    mkdir -m 1777 "$SUNMMIO_JOB/tmp"
    trap 'if [[ -s "$SUNMMIO_JOB/cid" ]]; then stop_container; fi' EXIT
    echo "Starting $image with --pull=$pull"
    docker run --detach --init --rm --pull="$pull" --cidfile "$SUNMMIO_JOB/cid" \
        --ipc=host --cap-add NET_ADMIN --sysctl net.ipv4.tcp_mtu_probing=2 \
        --mount "type=bind,src=$GITHUB_WORKSPACE,dst=$GITHUB_WORKSPACE" \
        --mount type=bind,src=/opt/ci-cache/sunmmio,dst=/ci-cache \
        --mount "type=bind,src=$SUNMMIO_JOB/tmp,dst=/tmp" \
        --mount "type=bind,src=$SUNMMIO_JOB/env,dst=/run/sunmmio.env" \
        --workdir "$GITHUB_WORKSPACE" \
        -e GITHUB_WORKSPACE -e CI -e GITHUB_ACTIONS \
        -e RUNNER_TEMP=/tmp -e RUNNER_UID="$(id -u)" -e RUNNER_GID="$(id -g)" \
        -e SUNMMIO_ENV_FILE=/run/sunmmio.env \
        -e http_proxy -e https_proxy -e no_proxy -e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY \
        -e PYTHONDEVMODE -e PYTHONUNBUFFERED -e PYTHONPATH -e PIP_USER -e COLUMNS \
        -e FORCE_COLOR -e CLICOLOR_FORCE -e UV_INDEX_STRATEGY -e UV_HTTP_TIMEOUT \
        -e CLANG_TIDY_CMAKE_OPTIONS -e CMAKE_ARGS -e XDG_CACHE_HOME -e PIP_CACHE_DIR \
        -e UV_CACHE_DIR -e UV_LINK_MODE=copy -e PRE_COMMIT_HOME -e NPUIR_CACHE_ROOT -e LLVM_SDK_COMPILE_JOBS \
        -e LLVM_SDK_LINK_JOBS -e CLANG_TIDY_JOBS -e CLANG_TIDY_VENV -e TEST_VENV \
        -e CLANG_TIDY_BUILD_DIR -e RUN_CLANG_TIDY_SCRIPT \
        --entrypoint sleep -- "$image" 4h

    if [[ "$sunsim" == true ]]; then
        docker container inspect --format 'A4E image ID {{.Image}}' "$(<"$SUNMMIO_JOB/cid")"
        docker exec "$(<"$SUNMMIO_JOB/cid")" bash -ec '
            test -r /opt/sunmmio/env.sh
            test -x /opt/sunmmio/check.sh
            test -r /opt/sunmmio/wheels/sunsim-0.0.7-py3-none-any.whl
        ' || { echo "::error::$image is missing the A4E runtime or sunsim wheel."; exit 1; }
    fi
    echo "sunsim=$sunsim" >> "$GITHUB_OUTPUT"
    echo "SUNMMIO_JOB=$SUNMMIO_JOB" >> "$GITHUB_ENV"
    trap - EXIT
}

run_step() {
    local cid
    cid=$(<"$SUNMMIO_JOB/cid")
    # Only share this step's script. Keep runner credentials and file commands on the host.
    docker cp "$1" "$cid:/tmp/sunmmio-step.sh"
    exec docker exec --env-file "$SUNMMIO_JOB/env" "$cid" \
        bash --noprofile --norc -eo pipefail /tmp/sunmmio-step.sh
}

stop_container() {
    local cid cleanup_status=0
    cid=$(<"$SUNMMIO_JOB/cid")
    # The venv and build files belong to container root. Clean them before Docker exits.
    docker exec --workdir / "$cid" /usr/bin/find /tmp -xdev -mindepth 1 -delete || cleanup_status=$?
    docker stop -t 10 "$cid"
    rmdir "$SUNMMIO_JOB/tmp"
    return "$cleanup_status"
}

case "${1:-}" in
    start) start_container ;;
    exec) run_step "$2" ;;
    stop) stop_container ;;
    *) echo "Usage: $0 start | exec SCRIPT | stop" >&2; exit 2 ;;
esac
