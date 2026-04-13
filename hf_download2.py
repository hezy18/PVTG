from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

repo_id = "VideoThumbnailGen/VideoThumbnailGen"
subdir = "output/original_dataset/youtube/hpcvtg_phdyoutube_thumbnail"
local_dir = "imgs/baselines/Youtube"

api = HfApi()

items = api.list_repo_tree(
    repo_id=repo_id,
    repo_type="dataset",
    path_in_repo=subdir,
    recursive=True,
)

files = [x.path for x in items if isinstance(x, RepoFile)]

print(f"Found {len(files)} files under {subdir}")

for i, f in enumerate(files, 1):
    print(f"[{i}/{len(files)}] {f}")
    hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=f,
        local_dir=local_dir,
    )
