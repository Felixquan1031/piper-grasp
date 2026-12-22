"""Run existing grasp/place workers with support for a measured dog offset."""
import sys


def main():
    kind=sys.argv.pop(1)
    from adjusted_placement import install
    install()
    if kind=='gpu':
        import gpu_deferred_grasp
        return gpu_deferred_grasp.main()
    if kind=='place_only':
        import placement_only
        return placement_only.main()
    raise ValueError('交接执行器适配类型无效')


if __name__=='__main__':main()
