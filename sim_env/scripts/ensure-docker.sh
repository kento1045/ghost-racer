#!/bin/sh
# Make the selected Docker engine available before inspecting or building images.
set -eu

if docker info >/dev/null 2>&1; then
    exit 0
fi

# On a Mac, start Desktop only for its local sockets. Preserve remote contexts.
endpoint=${DOCKER_HOST:-}
if [ -n "${DOCKER_CONTEXT:-}" ] || [ -z "$endpoint" ]; then
    endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
fi
case "$(uname -s):$endpoint" in
    Darwin:unix:///var/run/docker.sock|"Darwin:unix://$HOME/.docker/run/docker.sock")
        echo 'Starting Docker Desktop…'
        docker desktop start --timeout 120
        ;;
esac

# Report the original engine error if the selected endpoint is still unavailable.
docker info >/dev/null
