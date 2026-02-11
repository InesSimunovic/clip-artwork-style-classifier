import datasets
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from collections import Counter
from .config import SELECTED_STYLE_IDS, get_label_maps, RANDOM_SEED

def get_filtered_dataset():
    ds = datasets.load_dataset("huggan/wikiart", split="train")
    style_names = ds.features["style"].names
    label2id = {sid: i for i, sid in enumerate(SELECTED_STYLE_IDS)}

    def keep_example(ex):
        return (
            ex["style"] in SELECTED_STYLE_IDS
            and ex["artist"] is not None
            and ex["artist"] != ""
            and ex["image"] is not None
        )
    filtered = ds.filter(keep_example)

    def add_fields(ex):
        style_id = ex["style"]
        ex["style_name"] = style_names[style_id]
        ex["label"] = label2id[style_id]
        return ex
    filtered = filtered.map(add_fields)

    return filtered


def split_random(ds):
    indices = list(range(len(ds)))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=RANDOM_SEED)
    train_ds = ds.select(train_idx)
    test_ds = ds.select(test_idx)
    return train_ds, test_ds

def split_by_artist(ds):
    artists = ds["artist"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    idx = list(range(len(ds)))
    train_idx, test_idx = next(gss.split(idx, groups=artists))
    train_ds = ds.select(train_idx)
    test_ds = ds.select(test_idx)
    assert set(train_ds["artist"]).isdisjoint(set(test_ds["artist"])), "Artist overlap detected!"
    return train_ds, test_ds

def print_style_distribution(ds):
    style_counts = Counter(ds["style"])
    print("Top style counts:")
    for style, count in style_counts.most_common(12):
        print(f"{style}: {count}")


    
if __name__ == "__main__":
    ds = get_filtered_dataset()
    print(f"Total filtered dataset size: {len(ds)}")
    print_style_distribution(ds)
    
    train_r, test_r = split_random(ds)
    print(f"Random split - Train: {len(train_r)}, Test: {len(test_r)}")
    

    