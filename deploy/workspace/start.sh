#!/bin/sh
set -eu

disk=/var/lib/workspace-disk/workspace.ext4
legacy=/var/lib/workspace-legacy/files
ready=/tmp/.workspace-ready

if [ ! -e "$disk" ]; then
    umask 077
    staging="$disk.new"
    rm -f "$staging"
    truncate -s "$WORKSPACE_DISK_BYTES" "$staging"
    mkfs.ext4 -q -F -b 4096 -i 65536 -m 0.2 -O '^has_journal' -E root_owner=10001:10001 -d "$legacy" "$staging"
    sync "$staging"
    mv -T "$staging" "$disk"
    sync -f "$disk"
else
    test "$(stat -c %s "$disk")" -eq "$WORKSPACE_DISK_BYTES"
    e2fsck -p "$disk" || test "$?" -eq 1
fi

rm -f "$ready"
fuse2fs -f -o allow_other,default_permissions,nosuid,nodev "$disk" /workspace &
filesystem=$!
trap 'kill -TERM "$filesystem" 2>/dev/null || true; wait "$filesystem" || true' EXIT
trap 'exit 0' TERM INT
while ! mountpoint -q /workspace; do
    kill -0 "$filesystem"
    sleep 0.25
done
touch "$ready"
wait "$filesystem"
