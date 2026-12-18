"""Make container output exchange writable by the actual host API worker."""
import os


def prepare_exchange_directories(out):
    owner = out.parent.stat()
    uid = int(os.environ.get('SPOT_HOST_UID', owner.st_uid))
    gid = int(os.environ.get('SPOT_HOST_GID', owner.st_gid))
    if uid < 0 or gid < 0:
        raise ValueError('Host UID and GID must be nonnegative')
    for name in ('requests', 'responses', 'observations', 'commands'):
        directory = out / name
        directory.mkdir()
        if os.getuid() == 0:
            os.chown(directory, uid, gid)
