#!/usr/bin/env bash
# Runs what pack.sh made on old and new systems, without a network. Needs Docker.
#
#     tools/release/try.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd target/release && sha256sum --check --quiet bstats-linux-x64.tar.gz.sha256)
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
tar -xzf target/release/bstats-linux-x64.tar.gz -C "$folder"
cp examples/penguins.csv "$folder"
chmod -R a+rX "$folder"
# From 2014, from 2018, one with musl, and a recent one.
for system in centos:7 ubuntu:18.04 alpine:3.20 debian:12; do
    docker pull --quiet "$system" > /dev/null
    said=$(docker run --rm --network none -v "$folder:/d:ro" "$system" /d/bstats-linux-x64/bstats compare /d/penguins.csv --value body_mass_g --by sex --text)
    case $said in
        *"male minus female: 683.4 (95% interval 526.2 to 840.6)"*) echo "$system: ok" ;;
        *) echo "$system: $said" >&2; exit 1 ;;
    esac
done
