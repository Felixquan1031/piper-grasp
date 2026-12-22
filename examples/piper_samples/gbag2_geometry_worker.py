"""gbag2 geometry worker using gbag2's exact image-two target policy."""
import multiprocessing as mp
import sys

import gbag_geometry_worker as original


def _serve(connection, cancelled):
    import gbag2
    gbag2._install_gbag2_policy()
    # The original worker imports a module named ``gbag`` inside the child.
    # Point that name at gbag2 so the child uses the same fixed-target policy
    # as the parent while retaining the original IPC implementation.
    sys.modules['gbag'] = gbag2
    original._serve(connection, cancelled)


class GeometryWorker(original.GeometryWorker):
    def __init__(self, cancel=lambda: None):
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.cancelled = context.Event()
        self.cancel = cancel
        self.process = context.Process(
            target=_serve, args=(child, self.cancelled), daemon=True)
        self.process.start()
        child.close()
        self.closed = False
        try:
            self._receive(30.)
        except BaseException:
            self.close()
            raise
