"""Extra controller-training data: mappers, config hash, splits / loader on local files, graded run folders and the
cross-GPU comparison with a stub generator. CPU only.

Run: `python tests/adaloop/test_extra_train.py` (or pytest) from the repo root.
"""
import io
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adaloop import api
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS
from adaloop.data.cauldron_rows import PARSERS, cauldron_turn
from adaloop.data.extra_train_rows import KEEP, TRAIN_ROWS
from adaloop.orchestration import grid
from adaloop.orchestration.evaluate import result_row
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult

ROOT = Path(__file__).resolve().parents[2]
GRID_HASH_PACE = "9a2efe447ebd"  # of the running grid (ADALOOP_SERVER=pace)


@contextmanager
def _patched(*changes):
    """(object, name, value) replaced for the block."""
    old = [(obj, name, getattr(obj, name)) for obj, name, _ in changes]
    try:
        for obj, name, value in changes:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, value in old:
            setattr(obj, name, value)


def _raises(call, text: str) -> None:
    try:
        call()
    except ValueError as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError(f"expected a ValueError with {text!r}")


def test_hash_is_the_grids() -> None:
    before = os.environ.get("ADALOOP_SERVER")
    os.environ["ADALOOP_SERVER"] = "pace"
    try:
        cfg = api.load_config(ROOT / "configs" / "extra_datasets.yaml")
        assert api.config_hash(api.grid_config(cfg)) == GRID_HASH_PACE
        assert cfg["batch_grouping"] is None and cfg["grid_batch"]["size"] == 8
        assert api.extra_dir(api.grid_config(cfg), ROOT, tag="a100").name == "extra_b8_padded_a100"
    finally:
        os.environ.pop("ADALOOP_SERVER") if before is None else os.environ.update(ADALOOP_SERVER=before)
    cauldron = [f"cauldron_{subset}" for subset in PARSERS if subset not in ("nlvr2", "multihiertt")]
    assert list(cfg["extra_benchmarks"]["sets"]) == [*TRAIN_ROWS, *cauldron]
    for name in cauldron:
        bcfg = cfg["extra_benchmarks"]["sets"][name]
        assert bcfg["repo"] == "HuggingFaceM4/the_cauldron" and bcfg["sizes"] == {"ctrl_train": 0, "dev": 32}
        assert bcfg["files"][0].startswith(bcfg["cauldron"] + "/") and name == f"cauldron_{bcfg['cauldron']}"
    print("✓ PASS extra: config has the grid's hash; batch 8 padded")


def test_rows() -> None:
    mv = {"pid": "3", "query": "Hint. Question. Choices", "answer": "145°", "question_type": "multi_choice",
          "choices": ["135°", "145°"], "answer_type": "text"}
    assert TRAIN_ROWS["mathvista"](mv, 0)[2:] == (("B", "145°"), "multi_choice", "mc", ["135°", "145°"])
    free = {**mv, "question_type": "free_form", "choices": None, "answer": "1.2", "answer_type": "float"}
    assert TRAIN_ROWS["mathvista"](free, 0)[4] == "exact_num"
    assert TRAIN_ROWS["mathvista"]({**free, "answer_type": "list"}, 0)[4] == "judge"
    vt = {"problem": "<image> What?", "solution": "11:00", "data_source": "s"}
    assert TRAIN_ROWS["visionthink"](vt, 7) == ("7", "What?", ("11:00",), "s", "judge", None)
    doc = {"questionId": "5", "question": "q", "answers": ["a", "A"], "question_types": ["form"]}
    assert TRAIN_ROWS["docvqa"](doc, 0)[4] == "anls"
    graders = {"chartqa": "relaxed", "clevr": "exact", "mmstar": "mc", "realworldqa": "mc"}
    probe_rows = {"question": "q", "answer": "B", "type": "t", "filename": "a.png", "question_type": "t", "index": 1,
                  "category": "c"}
    for name, grader in graders.items():
        assert TRAIN_ROWS[name](probe_rows, 0)[4] == grader
    mathv = {"id": "4", "question": "How many? <image1>", "options": [], "answer": "6", "subject": "counting"}
    assert TRAIN_ROWS["mathvision"](mathv, 0) == ("4", "How many?", ("6",), "counting", "exact_num", None)
    pictured = TRAIN_ROWS["mathvision"]({**mathv, "options": ["A", "B"], "answer": "B"}, 0)
    assert pictured[2] == ("B", "B") and pictured[4] == "mc" and "\nA. A" not in pictured[1]
    listed = TRAIN_ROWS["mathvision"]({**mathv, "options": ["3 cm", "4 cm"], "answer": "B"}, 0)
    assert listed[2] == ("B", "4 cm") and "\nB. 4 cm" in listed[1]
    pro = {"id": "t_1", "question": "<image 1> shows?", "options": str([f"o{n}" for n in range(10)]), "answer": "J",
           "subject": "Art", "image_1": {"bytes": b"x"}, **{f"image_{n}": None for n in range(2, 8)}}
    record = TRAIN_ROWS["mmmu_pro"](pro, 0)
    assert record[2] == ("J", "o9") and "\nJ. o9" in record[1]
    assert api.grade("mc", "J", list(record[2]), record[5]) == 1.0
    assert KEEP["mmmu_pro"](pro) and not KEEP["mmmu_pro"]({**pro, "image_2": {"bytes": b"y"}})
    pope = {"id": "0", "question": "Is there a dog?", "answer": "yes", "category": "adversarial"}
    assert TRAIN_ROWS["pope"](pope, 0)[4] == "yesno"
    ocr = {"dataset": "IIIT5K", "question": "q", "question_type": "Regular", "answer": ["CENTRE"]}
    assert TRAIN_ROWS["ocrbench"](ocr, 3)[::2] == ("3", ("CENTRE",), "ocr")
    assert TRAIN_ROWS["ocrbench"]({**ocr, "dataset": "HME100k"}, 3)[4] == "ocr_math"
    assert api.grade("ocr", "The Centre.", ["CENTRE"]) == 1.0 and api.grade("ocr", "cent re", ["CENTRE"]) == 0.0
    assert api.grade("ocr_math", "x^{2}=4", ["x ^ { 2 } = 4\n"]) == 1.0
    assert api.grade("ocr_math", "X=4", ["x = 4"]) == 0.0 and api.grade("ocr", None, ["a"]) == 0.0
    shot = {"instruction": "close this window", "bbox": [0.9, 0.1, 1.0, 0.2], "data_type": "icon"}
    record = TRAIN_ROWS["screenspot"](shot, 2)
    assert record[0] == "2" and "close this window" in record[1] and record[4] == "point"
    box = list(record[2])
    for pred in ("(950, 150)", "x=950, y=150", "0.95, 0.15", "[900, 100, 1000, 200]", "(950,150)."):
        assert api.grade("point", pred, box) == 1.0, pred
    for pred in ("(150, 950)", "(1824, 162)", "950", "top right", None):
        assert api.grade("point", pred, box) == 0.0, pred
    baby = {"taskId": 5, "question": "Which?", "subtype": "3D Views", "ansType": "choice", "options": ["1", "2", "3"],
            "choiceAns": 2, "blankAns": None}
    record = TRAIN_ROWS["babyvision"](baby, 0)
    assert record[0] == "5_0" and record[2] == ("C", "3") and record[4] == "mc"
    assert api.grade("mc", "3", list(record[2]), record[5]) == api.grade("mc", "C", list(record[2]), record[5]) == 1.0
    blank = TRAIN_ROWS["babyvision"]({**baby, "ansType": "blank", "options": [], "blankAns": "(4,7)"}, 0)
    assert blank[2:] == (("(4,7)",), "3D Views", "judge", None)
    print("✓ PASS extra: row mappers and graders")


def _png(seed: int, height: int = 48) -> bytes:
    box = (-2 + 0.13 * seed, -1.5, 1 + 0.07 * seed, 1.5)
    buffer = io.BytesIO()
    Image.effect_mandelbrot((64, height), box, 40 + seed).convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


def test_splits_and_loader() -> None:
    n = 40  # two questions per image; images 18 and 19 are too tall
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # an arrow stream shard with the metadata `datasets` stores for an image column, written with pyarrow
        columns = {"images": [{"bytes": _png(i // 2, 100 if i // 2 >= 18 else 48), "path": None} for i in range(n)],
                   "problem": [f"<image> q{i}" for i in range(n)], "solution": [str(i) for i in range(n)],
                   "data_source": ["s"] * n}
        text = {"dtype": "string", "_type": "Value"}
        meta = {"info": {"features": {"images": {"_type": "Image"}, **dict.fromkeys(list(columns)[1:], text)}}}
        schema = pa.schema([("images", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                            *((name, pa.string()) for name in list(columns)[1:])],
                           metadata={"huggingface": json.dumps(meta)})
        (tmp / "repo").mkdir()
        files = ["data-00000-of-00001.arrow"]
        with pa.ipc.new_stream(str(tmp / "repo" / files[0]), schema) as writer:
            writer.write_table(pa.Table.from_pydict(columns, schema=schema))
        cfg = {"splits": {"seed": 42}, "extra_benchmarks": {
            "sizes": {"ctrl_train": 12, "dev": 4}, "image_fracs": {"ctrl_train": 0.6, "dev": 0.4},
            "sets": {"visionthink": {"repo": str(tmp / "repo"), "files": files, "source_split": "train",
                                     "max_height": 60, "manifest": "m.json"}}}}
        eval_image = Image.open(io.BytesIO(_png(0))).convert("RGB")
        hashes = [(api.phash(eval_image), api.dhash(eval_image))]
        manifest = api.build_extra_train_splits(cfg, "visionthink", hashes, {"phash_max": 0, "dhash_max": 0}, tmp)
        assert manifest["dropped_near_eval"] and manifest["n_dropped_tall_images"] == 2
        ids = [q for split in manifest["splits"].values() for q in split]
        assert len(ids) == len(set(ids)) == 16 and not {"0", "1", "36", "37", "38", "39"} & set(ids)
        assert not set(manifest["images"]["ctrl_train"]) & set(manifest["images"]["dev"])
        items = api.load_extra_train(cfg, "visionthink", root=tmp)
        assert [item.split for item in items] == ["ctrl_train"] * 12 + ["dev"] * 4
        assert [item.item_id for item in items] == manifest["splits"]["ctrl_train"] + manifest["splits"]["dev"]
        assert items[0].meta == {"grader": "judge", "choices": None} and items[0].question == f"q{items[0].item_id}"
        assert len(api.load_extra_train(cfg, "visionthink", limit=3, root=tmp)) == 3
        # per-set override: no ctrl_train, dev drawn from all images
        cfg["extra_benchmarks"]["sets"]["visionthink"].update(
            sizes={"ctrl_train": 0, "dev": 32}, image_fracs={"ctrl_train": 0.0, "dev": 1.0}, manifest="dev.json")
        manifest = api.build_extra_train_splits(cfg, "visionthink", hashes, {"phash_max": 0, "dhash_max": 0}, tmp)
        assert manifest["splits"]["ctrl_train"] == [] and len(manifest["splits"]["dev"]) == 32
        items = api.load_extra_train(cfg, "visionthink", root=tmp)
        assert len(items) == 32 and {item.split for item in items} == {"dev"}
        assert not {"0", "1"} & {item.item_id for item in items}
    print("✓ PASS extra: splits image-disjoint, height and eval-overlap filters, loader (arrow shard)")


def _parse(subset: str, user: str, reply: str):
    """The (question, answers, grader, choices) of one turn, None if it is not usable."""
    return PARSERS[subset](user, reply)


def test_cauldron_parsers() -> None:
    """Real turns of HuggingFaceM4/the_cauldron (dataset viewer), long texts shortened."""
    user = "Question: Find x.\nChoices:\nA. 3\nB. 4\nC. 6\nD. 7\nAnswer with the letter."
    question, answers, grader, choices = _parse("intergps", user, "Answer: B")
    assert answers == ("B", "4") and choices == ["3", "4", "6", "7"] and grader == "mc"
    assert "\nD. 7\nAnswer with the option's letter" in question and "Answer with the letter." not in question
    assert api.grade("mc", "B", list(answers), choices) == api.grade("mc", "4", list(answers), choices) == 1.0
    assert api.grade("mc", "C", list(answers), choices) == 0.0
    assert _parse("tqa", "Question: q\nChoices:\nA. 6.\nB. 4.\nAnswer with the letter.", "Answer: B")[1] == ("B", "4.")
    user = ("Where does this man eat pizza?\nPick the right solution, then justify: 'Answer: answer\nRationale: "
            "rationale.'\nOptions: Office, cafe, motel, outside.")
    question, answers, grader, choices = _parse("aokvqa", user, "Answer: office.\nRationale: The man is at a desk.")
    assert answers == ("A", "Office") and "Rationale" not in question and "\nD. outside\n" in question
    user = "What is the man by the bags awaiting?\nSelect one.\nOptions: Skateboarder, train, delivery, cab."
    assert _parse("aokvqa", user, "Cab.")[1] == ("D", "cab")
    assert _parse("raven", "Which figure should complete the logical sequence?", "A")[1:3] == (("A",), "mc")
    assert _parse("raven", "Is it accurate? Yes or No?", "No.") is None  # the two-image variant
    assert _parse("figureqa", "Is Coral the maximum?\nAnswer yes or no.", "Yes.")[1:3] == (("yes",), "yesno")
    assert api.grade("yesno", "No, it is not.", ["no"]) == 1.0
    assert _parse("clevr_math", "Subtract all balls. How many objects are left?\nBe succinct.", "4.")[1] == ("4",)
    reply = "So the perimeter is $15 + 7 + 15 + 13 = 50$. Therefore the final answer is 50."
    assert _parse("geomverse", "compute the perimeter", reply)[1:3] == (("50",), "clean_num")
    asked = "A magazine editor looked at her sales figures. How many more copies were sold in February than in November?"
    solved = "Find the numbers in the table.\nFebruary: 5,211\nNovember: 3,874\n1,337 more copies were sold."
    assert _parse("tabmwp", asked, solved)[1] == ("1,337",)
    asked = "The members tallied the plants. How many gardens have at least 47 plants?"
    assert _parse("tabmwp", asked, "You counted 13 leaves.\n13 gardens have at least 47 plants.")[1] == ("13",)
    assert _parse("tabmwp", asked, "Count the leaves in stem 4.") is None
    assert _parse("tabmwp", "Does he have enough?", "$1,044 is less than $1,082.") is None
    assert _parse("finqa", "text\nWhat is the rate?", "\nComputations: (2.34% - 2.05%)\nAnswer: 0.0029.")[1] == ("0.0029",)
    assert _parse("finqa", "q", "\nComputations: (a > b)\nAnswer: yes.")[1] == ("yes",)
    assert _parse("tat_qa", "q", "(39,506-37,792)/37,792 \nAnswer: 4.54.")[1] == ("4.54",)
    assert _parse("tat_qa", "q", "$14,762, $23,713.") is None and _parse("tat_qa", "q", "11,780, 24,574.") is None
    assert _parse("tat_qa", "q", "16,284.")[1] == ("16,284",)
    assert _parse("hitab", "q", "Shakhter karagandy.")[1] == ("Shakhter karagandy",)
    assert _parse("robut_wtq", "Parse it?", "{'header': ['#', 'Player'], 'rows': []}") is None
    assert _parse("mapqa", "q", "New Jersey, Ohio, Wisconsin.") is None and _parse("mapqa", "q", "N/A.") is None
    assert _parse("mapqa", "q", "24.4%-24.8%.")[1:3] == (("24.4%-24.8%",), "exact")
    assert _parse("multihiertt", "q (in million)", "\nComputations: ((10881 + 8729) / 2)\nAnswer: 9805.0.")[1] == ("9805.0",)
    assert _parse("screen2words", "Describe it.", "Settings page of an app.")[2] == "judge"

    # one turn per row, seeded; TAT-QA's later turns get turn 1's page text; HiTab keeps turn 1
    texts = [{"user": "Page text.\nMore text.\nWhat is listed?", "assistant": "Rate of inflation, rate of salaries."},
             {"user": "How much is the 2019 rate?\nAnswer scale should be: percent.", "assistant": "2.9."}]
    number, (question, answers, _, _) = cauldron_turn("tat_qa", texts, 0, 42)
    assert number == 1 and question.startswith("Page text.\nMore text.\nHow much is the 2019") and answers == ("2.9",)
    assert "What is listed?" not in question
    many = [{"user": f"q{n}\nAnswer yes or no.", "assistant": "Yes."} for n in range(12)]
    picks = {cauldron_turn("figureqa", many, index, 42)[0] for index in range(50)}
    assert len(picks) > 3 and cauldron_turn("figureqa", many, 7, 42) == cauldron_turn("figureqa", many, 7, 42)
    assert cauldron_turn("hitab", [{"user": "q", "assistant": "a, b."}, {"user": "r", "assistant": "8."}], 0, 42) is None
    print("✓ PASS extra: Cauldron turn parsers and the seeded turn choice")


def test_clean_num() -> None:
    def right(pred: str, gold: str) -> bool:
        return api.grade("clean_num", pred, [gold]) == 1.0

    for pred, gold in (("16284", "16,284"), ("16,284 thousand", "16,284"), ("$1.26", "1.26"), ("1.26 dollars", "1.26"),
                       ("$895", "$895"), ("13 gardens", "13"), ("9805", "9805.0"), ("51", "51.0"), ("-$27", "-27"),
                       ("(27)", "-27"), ("0.29%", "0.0029"), ("4.54%", "4.54"), ("93.5%", "93.5"), ("-5.3%", "-0.05315"),
                       ("31%", "0.30983"), ("three", "3"), ("about 42", "42"), ("Yes.", "yes"),
                       ("Wolfe Tones", "Wolfe Tones"), ("1,337.", "1,337"), ("59.6", "59.60")):
        assert right(pred, gold), (pred, gold)
    for pred, gold in (("12400", "12,467"), ("16", "16.29"), ("0.0", "0.02"), ("2.9", "0.029"), ("-27", "27"),
                       ("2011-12", "2011"), ("1 and 2", "1"), ("no", "yes"), ("10", "10 downing street"),
                       ("many", "3"), ("", "3")):
        assert not right(pred, gold), (pred, gold)
    # the older numeric graders are as they were
    assert api.grade("relaxed", "$100", ["100"]) == 0.0 and api.grade("exact_num", "13 gardens", ["13"]) == 0.0
    print("✓ PASS extra: clean_num (currency, units, %, thousands, rounding)")


def test_cauldron_splits_and_loader() -> None:
    struct = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    turns = pa.list_(pa.struct([("user", pa.string()), ("assistant", pa.string()), ("source", pa.string())]))
    n = 12  # rows 0..9 one image each, 10 has two, 11 repeats the image of row 2
    images = [[{"bytes": _png(i), "path": None}] for i in range(10)]
    images += [images[0] + images[1], images[2]]
    texts = [[{"user": f"q{i}\nAnswer yes or no.", "assistant": "Yes.", "source": "s"}] for i in range(n)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "repo").mkdir()
        pq.write_table(pa.table({"images": pa.array(images, struct), "texts": pa.array(texts, turns)}),
                       tmp / "repo" / "a.parquet")
        cfg = {"splits": {"seed": 42}, "extra_benchmarks": {
            "sizes": {"ctrl_train": 0, "dev": 6}, "image_fracs": {"ctrl_train": 0.0, "dev": 1.0},
            "sets": {"cauldron_vsr": {"repo": str(tmp / "repo"), "files": ["a.parquet"], "source_split": "train",
                                      "cauldron": "vsr", "manifest": "m.json"}}}}
        hashes = [tuple(fn(Image.open(io.BytesIO(_png(i))).convert("RGB")) for fn in (api.phash, api.dhash))
                  for i in (0, 1)]
        dedupe = {"phash_max": 0, "dhash_max": 0}
        _raises(lambda: api.build_extra_train_splits(cfg, "cauldron_vsr", hashes[:1], dedupe, tmp), "post_hashes")
        manifest = api.build_extra_train_splits(cfg, "cauldron_vsr", hashes[:1], dedupe, tmp, post_hashes=hashes[1:])
        ids = manifest["splits"]["dev"]
        assert len(ids) == 6 and manifest["splits"]["ctrl_train"] == [] and not {"0", "1", "10"} & set(ids)
        assert len(manifest["images"]["dev"]) == 6 and manifest["n_post_images"] == 1
        items = api.load_extra_train(cfg, "cauldron_vsr", root=tmp)
        assert [item.item_id for item in items] == ids and {item.split for item in items} == {"dev"}
        assert items[0].question == f"q{ids[0]}\nAnswer yes or no." and items[0].answers == ("yes",)
        assert items[0].meta == {"grader": "yesno", "choices": None} and items[0].benchmark == "cauldron_vsr"
        cfg["extra_benchmarks"]["sizes"]["dev"] = 20
        cfg["extra_benchmarks"]["sets"]["cauldron_vsr"]["manifest"] = "few.json"
        assert api.build_extra_train_splits(cfg, "cauldron_vsr", [], dedupe, tmp, post_hashes=[]) is None
        assert not (tmp / "few.json").exists()
        _raises(lambda: api.post_store_hashes(tmp / "nowhere"), "no post-training candidate store")

        multi = {"splits": {"seed": 42}, "multiimage": {
            "cauldron": "vsr", "repo": str(tmp / "repo"), "files": ["a.parquet"], "n_items": 1, "min_images": 2,
            "max_images": 2}}
        item, = api.load_multiimage(multi, [], dedupe)
        assert item.item_id == "10" and len(item.meta["images"]) == 2 and item.meta["grader"] == "yesno"
        _raises(lambda: api.load_multiimage(multi, hashes[1:], dedupe), "only 0 of 1")
    print("✓ PASS extra: Cauldron splits (one image per item, eval and post-training exclusions) and loaders")


def _stub_cells(shift: float):
    """`run_items_cells` without a model: answers "yes"; `shift` moves h_last, as another GPU would."""
    def run(vlm, items, cfg):
        out = []
        alone = len(items) == 1  # a batch of one takes the batch-1 path, which times the item (as `generate_cell`)
        for item in items:
            rows, features = [], {}
            for k in cfg["k_grid"]:
                for R in cfg["R_grid"]:
                    gen = GenerationResult(token_ids=torch.tensor([5, 6]), text="yes", raw_text="yes<|end_message|>",
                                           n_input_tokens=20, n_visual_tokens=8, hit_limit=False,
                                           ttft_s=0.05 if alone else None, generate_s=0.1,
                                           peak_mem_gb=1.0 if alone else None, n_think_tokens=0, n_answer_tokens=2)
                    info = {"method": "divprune", "k": k, "res_px": 768, "n_vis_full": 8, "vit_s": 0.0,
                            "compression_s": 0.0, "compression_flops": 10, "fallback": None, "grid_hw": (2, 4)}
                    row = result_row(item, cfg, R, gen, batch_size=len(items), info=info)
                    rows.append({**row, "token_ids": [5, 6], "features": True})
                    scalars = dict.fromkeys(("delta_norm", "vis_attn_mass", "entropy", "kl_prev", "top1_prob",
                                             "tail_mass", "flops_readout", "flops_state", "n_tokens", "n_vis"), 1.0)
                    features[k, R] = {**scalars, "h_last": torch.tensor([1.0, shift], dtype=torch.float16),
                                      "top_logp": torch.zeros(32), "top_ids": torch.zeros(32, dtype=torch.int32)}
            out.append((rows, features))
        return out

    return run


def _items(graders: list[str]) -> list[Item]:
    image = Image.new("RGB", (32, 16))
    return [Item(item_id=str(i), benchmark="mathvista", split="dev", image_id=f"img{i}", image=image,
                 question=f"q{i}?", answers=("yes",), meta={"grader": grader, "choices": None})
            for i, grader in enumerate(graders)]


def _stubbed(gpu: str, shift: float = 0.0):
    return _patched((grid, "run_items_cells", _stub_cells(shift)), (grid, "cost_params", lambda model: SYNTHETIC_PARAMS),
                    (torch.cuda, "get_device_name", lambda *args: gpu))


def _cfg() -> dict:
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "extra_datasets.yaml"))
    return {**cfg, "benchmarks": {}, "batch_grouping": None}


def test_run_folder_and_check() -> None:
    items, cfg = _items(["exact", "judge", "judge"]), _cfg()
    n_cells = len(cfg["k_grid"]) * len(cfg["R_grid"])
    vlm = SimpleNamespace(model=None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "m.json").write_text((ROOT / "configs" / "splits" / "mvp_gqa.json").read_text())
        cfg["extra_benchmarks"]["sets"] = {"mathvista": {"manifest": "m.json"}}
        folder = tmp / "run"
        with _stubbed("H200"):
            n, _ = api.run_folder(vlm, items, items, items[:1], cfg, tmp, folder, {}, dataset="mathvista")
            assert n == 4 * n_cells or n == 6 * n_cells  # the re-run batch holds its unwritten neighbours
            assert api.run_folder(vlm, items, items, items[:1], cfg, tmp, folder, {}, dataset="mathvista")[0] == 0
            table = api.merge_grid(folder, cfg, params=SYNTHETIC_PARAMS)
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["gpu_type"] == "H200" and meta["kind"] == "extra" and meta["complete"]
        assert "grader" in (folder / "README.md").read_text()
        assert len(table) == 4 * n_cells and set(table["gpu_type"]) == {"H200"}
        assert {"question", "grader", "choices", "pred", "raw_output", "answers"} <= set(table.columns)
        assert table["correct"].dtype == float
        assert table[table["grader"] == "judge"]["correct"].isna().all()
        assert (table[table["grader"] == "exact"]["correct"] == 1.0).all()
        assert api.check_run(folder)
        with _stubbed("A100"):
            _raises(lambda: api.run_folder(vlm, items, items, [], cfg, tmp, folder, {}, dataset="mathvista"),
                    "was started on H200")
    print("✓ PASS extra: graded rows (judge left empty), resume, check_run, one GPU type per folder")


def test_cross_gpu_compare() -> None:
    items, cfg = _items(["exact", "exact"]), _cfg()
    vlm = SimpleNamespace(model=None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for gpu, shift in (("H200", 0.0), ("A100", 1.0)):
            with _stubbed(gpu, shift):
                api.run_folder(vlm, items, items, [], cfg, tmp, tmp / gpu, {})
        table = api.compare_gpu_runs(tmp / "H200", tmp / "A100")
        assert len(table) == len(cfg["k_grid"]) * len(cfg["R_grid"]) and (table["n"] == 2).all()
        assert (table["pred_agree"] == 100).all() and (table["correct_agree"] == 100).all()
        assert ((table["h_cos_mean"] - 2**-0.5).abs() < 1e-3).all()
        assert (api.compare_gpu_runs(tmp / "H200", tmp / "H200")["h_cos_min"] > 0.999).all()
    print("✓ PASS extra: cross-GPU agreement and h_last cosine per cell")


def test_default_rows_unchanged() -> None:
    item = Item(item_id="1", benchmark="gqa", split="dev", image_id="i", image=Image.new("RGB", (8, 8)),
                question="q", answers=("yes",))
    cfg = {**_cfg(), "k_grid": [1.0], "R_grid": [1]}
    rows = _stub_cells(0.0)(None, [item], cfg)[0][0]
    out = grid._grid_rows(rows, cfg, SYNTHETIC_PARAMS, 0, dict.fromkeys(
        ("model_variant", "n_copies", "gpu_type", "git_hash", "config_hash", "seed", "server", "torch_version",
         "transformers_version"), 1))
    assert list(out[0]) == grid.COLUMNS and out[0]["correct"] == 1.0
    assert not set(pd.DataFrame(out).columns) & set(grid.GRADED_COLUMNS)
    print("✓ PASS extra: GQA / TextVQA rows are as before")


def test_saved_extra_grid_complete_requires_every_matching_item_cell() -> None:
    cfg = {"k_grid": [1.0, 0.5], "R_grid": [1, 2]}
    dev = _items(["exact"])[0]
    train = Item(item_id="train", benchmark="mathvista", split="ctrl_train", image_id="train",
                 image=Image.new("RGB", (32, 16)), question="train?", answers=("yes",),
                 meta={"grader": "exact", "choices": None})
    items = [dev, train]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "configs").mkdir()
        (root / "configs" / "results.yaml").write_text("grid_extra:\n  - pulled\n")
        folder = root / "execution_results" / "pulled" / "mathvista"
        folder.mkdir(parents=True)
        digest = api.config_hash(cfg)
        rows = [{"benchmark": "mathvista", "item_id": dev.item_id, "split": "dev", "rerun_id": 0,
                 "config_hash": digest, "k": k, "R": R} for k in cfg["k_grid"] for R in cfg["R_grid"]]
        path = folder / "grid_rows.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert not api.saved_extra_grid_complete(cfg, root, "mathvista", items)
        assert api.saved_extra_grid_complete(cfg, root, "mathvista", [dev])

        path.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
        assert not api.saved_extra_grid_complete(cfg, root, "mathvista", [dev])

        path.write_text("".join(json.dumps({**row, "config_hash": "other"}) + "\n" for row in rows))
        assert not api.saved_extra_grid_complete(cfg, root, "mathvista", [dev])
    print("✓ PASS extra: pulled grids require every requested split, item, cell, and config hash")


if __name__ == "__main__":
    test_hash_is_the_grids()
    test_rows()
    test_splits_and_loader()
    test_cauldron_parsers()
    test_clean_num()
    test_cauldron_splits_and_loader()
    test_run_folder_and_check()
    test_cross_gpu_compare()
    test_default_rows_unchanged()
    test_saved_extra_grid_complete_requires_every_matching_item_cell()
