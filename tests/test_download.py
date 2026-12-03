import zipfile

from ipl.download import download


def test_extract_counts_json(tmp_path):
    zip_path = tmp_path / "ipl.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("1.json", "{}")
        z.writestr("2.json", "{}")
        z.writestr("README.txt", "hello")
    out = tmp_path / "out"
    n = download(url=zip_path.as_uri(), dest=out)
    assert n == 2
    assert (out / "1.json").exists() and (out / "2.json").exists()
    assert not (out / "README.txt").exists()
