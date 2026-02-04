import argparse
import os
import shutil


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset structure by copying or linking directories.")
    parser.add_argument("--source", required=True, help="Source root containing case folders")
    parser.add_argument("--dest", required=True, help="Destination root")
    parser.add_argument("--mode", choices=["copy", "link"], default="copy")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    for name in os.listdir(args.source):
        src = os.path.join(args.source, name)
        if os.path.isdir(src):
            dst = os.path.join(args.dest, name)
            if args.mode == "copy":
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                if os.path.exists(dst):
                    os.remove(dst)
                os.symlink(src, dst, target_is_directory=True)
    print("Prepared:", args.dest)


if __name__ == "__main__":
    main()


