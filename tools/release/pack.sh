#!/usr/bin/env bash
# Builds bstats for any 64-bit Linux on Intel or AMD, and packs it with a checksum into target/release.
#
#     tools/release/pack.sh
#
# Needs musl-dev, or BLOOD_MUSL_SYSROOT with the files of it. The program has musl inside, so it takes nothing from the system it runs on.
set -euo pipefail
cd "$(dirname "$0")/../.."
name=bstats-linux-x64
out=target/release
folder=$out/$name
rm -rf "$out"
mkdir -p "$folder/licenses"

# Processors since about 2013 have AVX2. For older ones it would be 4 times as slow. Said here so that it isn't taken from the computer that builds.
BLOOD_CPU=x86-64-v3 blood build --release --target x86_64-unknown-linux-musl bstats_cli.main -o "$folder/bstats"

if [[ $(readelf -l "$folder/bstats") == *INTERP* ]]; then echo "the program needs libraries from the system" >&2; exit 1; fi
version=$(sed -n 's/^ *version: "\(.*\)"$/\1/p' cli/package.blood)
[ "$("$folder/bstats" --version)" = "$version" ] || { echo "the program doesn't say that it is $version" >&2; exit 1; }

# Parts of Blood and all of musl are inside the program, and their licenses ask for these texts.
toolchain=$(dirname "$(readlink -f "$(command -v blood)")")
[ -f "$toolchain/THIRD-PARTY-NOTICES.md" ] || toolchain=$HOME/.blood/toolchains/v$(sed -n 's/^ *toolchain: "\(.*\)"$/\1/p' workspace.blood)
cp LICENSE "$folder"
cp "$toolchain/LICENSE" "$folder/licenses/blood.txt"
cp "$toolchain/THIRD-PARTY-NOTICES.md" "$toolchain/UNICODE-LICENSE.txt" "$folder/licenses"
cp "${BLOOD_MUSL_SYSROOT:-}/usr/share/doc/musl-dev/copyright" "$folder/licenses/musl.txt"
chmod -R u=rwX,go=rX "$folder"

# The same files give the same archive, whoever packs them and when.
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git log -1 --format=%ct)" -C "$out" -c "$name" | gzip -n > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
cat "$out/$name.tar.gz.sha256"
