"""MRgRT-Seg - Selective download (with pagination) of the outputs of a Kaggle notebook.

The CLI "kaggle kernels output" only reads the first page of the file list: for a
notebook that produces hundreds of files (nnU-Net), the useful files may be missing.
This script goes through all the pages, records the complete file list, then downloads
only those whose path matches the pattern (with resumption if the connection is cut).

Usage: python 17_recuperer_sorties.py <account/notebook> <destination_folder> <regex>
Authentication: that of the Kaggle CLI (variable KAGGLE_API_TOKEN = path of the token file).
No existing complete file is rewritten; nothing is deleted.
"""
import os
import re
import sys
import time


def list_outputs(owner, slug, page_size=200):
    """Returns (list of (name, url), log) by going through all the pages."""
    import kaggle  # the import authenticates the CLI (KAGGLE_API_TOKEN)
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    files, log, token = [], None, None
    with kaggle.api.build_kaggle_client() as client:
        for _ in range(2000):
            req = ApiListKernelSessionOutputRequest()
            req.user_name = owner
            req.kernel_slug = slug
            req.page_size = page_size
            if token:
                req.page_token = token
            resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
            if log is None and resp.log:
                log = resp.log
            files += [(f.file_name, f.url) for f in (resp.files or [])]
            token = resp.next_page_token
            if not token:
                break
    return files, log


def remote_size(url):
    import requests
    try:
        with requests.get(url, stream=True, timeout=60, headers={"Range": "bytes=0-0"}) as r:
            cr = r.headers.get("Content-Range", "")
            if r.status_code == 206 and "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            return int(r.headers.get("Content-Length", "0") or 0)
    except Exception:
        return 0


def download(url, out, tries=8, wait=10):
    """Download with resumption (HTTP Range header): a cut does not restart from zero."""
    import requests
    tmp = out + ".part"
    expected = remote_size(url)
    if os.path.isfile(out) and os.path.getsize(out) > 0 and (expected == 0 or os.path.getsize(out) == expected):
        return "deja present"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for a in range(1, tries + 1):
        have = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
        if expected and have > expected:
            os.remove(tmp); have = 0
        try:
            if expected and have == expected:
                break
            hdr = {"Range": "bytes=%d-" % have} if have else {}
            with requests.get(url, stream=True, timeout=120, headers=hdr) as r:
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"   # 200 = the server sends everything back
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            got = os.path.getsize(tmp)
            if expected and got != expected:
                raise IOError("incomplete download (%d/%d bytes)" % (got, expected))
            break
        except Exception as e:  # network cut: we resume where we stopped
            got = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
            print("    attempt %d/%d interrupted for %s (%d/%d bytes): %s" % (a, tries, os.path.basename(out), got, expected, str(e)[:120]), flush=True)
            if a < tries:
                time.sleep(wait)
    else:
        return "echec (fichier partiel garde : %s)" % os.path.basename(tmp)
    os.replace(tmp, out)
    return "telecharge"


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    ref, dest, pattern = argv
    owner, slug = ref.split("/", 1)
    rx = re.compile(pattern)
    os.makedirs(dest, exist_ok=True)
    files, log = list_outputs(owner, slug)
    with open(os.path.join(dest, "_liste_fichiers_kaggle.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(name for name, _ in files) + "\n")
    if log:
        with open(os.path.join(dest, slug + ".log"), "w", encoding="utf-8") as f:
            f.write(log)
    sel = [(n, u) for n, u in files if rx.search(n)]
    print("%s: %d output file(s), %d kept by the pattern" % (ref, len(files), len(sel)), flush=True)
    stats = {}
    for i, (name, url) in enumerate(sel, 1):
        out = os.path.join(dest, *name.split("/"))
        st = download(url, out)
        key = "echec" if st.startswith("echec") else st
        stats[key] = stats.get(key, 0) + 1
        if st != "deja present" and (i <= 5 or i % 20 == 0 or i == len(sel) or key == "echec"):
            print("  [%d/%d] %s : %s" % (i, len(sel), name, st), flush=True)
    print("Bilan : " + ", ".join("%s=%d" % kv for kv in sorted(stats.items())), flush=True)
    return 1 if stats.get("echec") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
