import argparse
import json
import os.path
import re
from pprint import pformat
from textwrap import indent

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
from ditk import logging
from hbutils.string import titleize, underscore
from hbutils.system import TemporaryDirectory
from hbutils.testing import vpip
from hfutils.operate import get_hf_client, upload_directory_as_directory
from hfutils.repository import hf_hub_repo_url, hf_hub_repo_file_url
from hfutils.utils import hf_normpath
from huggingface_hub import hf_hub_url, hf_hub_download
from thop import clever_format

from imgutils.data import load_image
from imgutils.preprocess import parse_torchvision_transforms
from imgutils.tagging import get_pixai_tags
from zoo.pixai_tagger.tags import load_tags
from zoo.utils import onnx_optimize, get_testfile, torch_model_profile_via_calflops
from .min_script import EndpointHandler
from .onnx import get_model
from .v1 import EndpointHandlerV1, get_v1_model, _CATEGORY_MAPS


def _is_v1_repo(src_repo: str) -> bool:
    with open(hf_hub_download(repo_id=src_repo, repo_type='model', filename='config.json'), 'r') as f:
        config = json.load(f)
    return config.get('model_type') == 'cls_vitdet' or 'tags_split' in config


def export(src_repo: str, export_dir: str, dst_repo: str = None, no_optimize: bool = False,
           enrich_tags: bool = True, profile_model: bool = True):
    is_v1 = _is_v1_repo(src_repo)
    logging.info(f'Exporting {src_repo!r} (version: {"v1+" if is_v1 else "v0.9"}) to {export_dir!r} ...')
    handler = EndpointHandlerV1(repo_id=src_repo) if is_v1 else EndpointHandler(repo_id=src_repo)
    meta_info = {'repo_id': src_repo}
    os.makedirs(export_dir, exist_ok=True)
    upload_dir = export_dir

    preprocessor = handler.transform
    preprocessor_file = os.path.join(upload_dir, 'preprocess.json')
    logging.info(f'Dumping preprocessor:\n{preprocessor}\nto file {preprocessor_file!r}.')
    with open(preprocessor_file, 'w') as f:
        json.dump({
            'stages': handler.preprocess_stages if is_v1 else parse_torchvision_transforms(handler.transform),
        }, f, sort_keys=True, ensure_ascii=False, indent=4)

    logging.info('Scanning tags ...')
    if is_v1:
        names, categories = [], []
        for category_name, count in handler.tags_split:
            names.extend(handler.tags[len(names):len(names) + count])
            categories.extend([_CATEGORY_MAPS[category_name]] * count)
        df_src_tags = pd.DataFrame({'name': names, 'category': np.array(categories, dtype=np.int32)})
    else:
        categories = np.zeros((len(handler.index_to_tag_map),), dtype=np.int32)
        idx = np.array(range(len(categories)))
        categories[idx < handler.gen_tag_count] = 0
        categories[idx >= handler.gen_tag_count] = 4
        df_src_tags = pd.DataFrame({
            'name': [v for _, v in sorted(handler.index_to_tag_map.items())],
            'category': categories,
        })

    if enrich_tags:
        df_tags = load_tags(df_src_tags)
    else:
        df_tags = df_src_tags.copy()
        df_tags['id'] = np.arange(len(df_tags))
        df_tags['tag_id'] = -1
        df_tags['count'] = -1
        df_tags = df_tags[['id', 'tag_id', 'name', 'category', 'count']]

    exts = []
    for titem in df_tags.to_dict('records'):
        if titem['category'] == 4:
            if titem['name'] in handler.character_ip_mapping:
                exts.append(handler.character_ip_mapping[titem['name']])
            else:
                exts.append([])
        else:
            exts.append([])
    df_tags['ips'] = list(map(json.dumps, exts))
    logging.info(f'Tags:\n{df_tags}')
    df_tags.to_csv(os.path.join(upload_dir, 'selected_tags.csv'), index=False)

    if is_v1:
        d_category_names = handler.categories
        d_category_thresholds = {cate_id: handler.category_thresholds[cate_name]
                                 for cate_id, cate_name in d_category_names.items()}
    else:
        d_category_names = {
            0: 'general',
            4: 'character',
        }
        d_category_thresholds = {
            0: handler.default_general_threshold,
            4: handler.default_character_threshold,
        }
    with open(os.path.join(upload_dir, 'categories.json'), 'w') as f:
        json.dump([
            {
                "category": cate_id,
                "name": cate_name,
            } for cate_id, cate_name in sorted(d_category_names.items())
        ], f, sort_keys=True, ensure_ascii=False, indent=4)
    df_th = pd.DataFrame([
        {
            "category": cate_id,
            "name": cate_name,
            'threshold': d_category_thresholds[cate_id]
        } for cate_id, cate_name in sorted(d_category_names.items())
    ])
    df_th.to_csv(os.path.join(upload_dir, 'thresholds.csv'), index=False)

    dummy_image = load_image(get_testfile('6125785.jpg'), mode='RGB', force_background='white')
    dummy_input = handler.transform(dummy_image)
    if isinstance(dummy_input, np.ndarray):
        dummy_input = torch.from_numpy(dummy_input)
    dummy_input = dummy_input.unsqueeze(0).to(handler.device)
    meta_info['input_size'] = dummy_input.shape[-1]

    flops, macs = None, None
    params = sum(p.numel() for p in handler.model.parameters())
    if profile_model:
        try:
            flops, params, macs = torch_model_profile_via_calflops(model=handler.model, input_=dummy_input)
        except Exception as err:
            logging.warning(f'Unable to profile FLOPs via calflops: {err!r}')
    meta_info['params'] = int(params)
    if flops is not None and macs is not None:
        meta_info['flops'] = flops
        meta_info['macs'] = macs

    if is_v1:
        wrapped_model, (conv_features, conv_logits, conv_preds) = get_v1_model(handler.model, dummy_input)
    else:
        wrapped_model, (conv_features, conv_logits, conv_preds) = get_model(handler.model, dummy_input)
    conv_features = conv_features.detach().cpu()
    conv_logits = conv_logits.detach().cpu()
    conv_preds = conv_preds.detach().cpu()
    meta_info['num_features'] = conv_features.shape[-1]
    meta_info['num_classes'] = conv_preds.shape[-1]
    new_meta_file = os.path.join(upload_dir, 'meta.json')
    logging.info(f'Saving metadata to {new_meta_file!r} ...')
    with open(new_meta_file, 'w') as f:
        json.dump(meta_info, f, indent=4, sort_keys=True, ensure_ascii=False)

    onnx_filename = os.path.join(upload_dir, 'model.onnx')
    with TemporaryDirectory() as td:
        temp_model_onnx = os.path.join(td, 'model.onnx')
        logging.info(f'Exporting temporary ONNX model to {temp_model_onnx!r} ...')
        torch.onnx.export(
            wrapped_model,
            dummy_input,
            temp_model_onnx,
            input_names=['input'],
            output_names=['embedding', 'logits', 'prediction'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'embedding': {0: 'batch_size'},
                'logits': {0: 'batch_size'},
                'prediction': {0: 'batch_size'},
            },
            opset_version=14,
            do_constant_folding=True,
            export_params=True,
            verbose=False,
            custom_opsets=None,
        )

        model = onnx.load(temp_model_onnx)
        if not no_optimize:
            logging.info('Optimizing onnx model ...')
            model = onnx_optimize(model)

        output_model_dir, _ = os.path.split(onnx_filename)
        if output_model_dir:
            os.makedirs(output_model_dir, exist_ok=True)
        logging.info(f'Complete model saving to {onnx_filename!r} ...')
        onnx.save(model, onnx_filename)

        session = onnxruntime.InferenceSession(onnx_filename)
        o_embeddings, = session.run(['embedding'], {'input': dummy_input.detach().cpu().numpy()})
        emb_1 = o_embeddings / np.linalg.norm(o_embeddings, axis=-1, keepdims=True)
        emb_2 = conv_features.numpy() / np.linalg.norm(conv_features.numpy(), axis=-1, keepdims=True)
        emb_sims = (emb_1 * emb_2).sum()
        logging.info(f'Similarity of the embeddings is {emb_sims:.5f}.')
        assert emb_sims >= 0.98, f'Similarity of the embeddings is {emb_sims:.5f}, ONNX validation failed.'

    hf_repo = dst_repo or src_repo
    with open(os.path.join(upload_dir, 'README.md'), 'w') as f:
        print('---', file=f)
        print('pipeline_tag: image-classification', file=f)
        print('base_model:', file=f)
        print(f'- {src_repo}', file=f)
        print('language:', file=f)
        print('- en', file=f)
        print('tags:', file=f)
        print('- image', file=f)
        print('- dghs-imgutils', file=f)
        print('library_name: dghs-imgutils', file=f)
        print('license: apache-2.0', file=f)
        print('---', file=f)
        print('', file=f)

        print(f'# ONNX Version for {src_repo}', file=f)
        print(f'', file=f)

        print(f'This is the ONNX-exported version of PixAI\'s tagger '
              f'[{src_repo}]({hf_hub_repo_url(repo_id=src_repo, repo_type="model")}).', file=f)
        print(f'', file=f)

        print(f'## Model Details', file=f)
        print(f'', file=f)
        print(f'- **Model Type:** Multilabel Image classification / feature backbone', file=f)
        print(f'- **Model Stats:**', file=f)
        if flops is not None and macs is not None:
            s_flops, s_params, s_macs = clever_format([flops, params, macs], "%.1f")
            print(f'  - Params: {s_params}', file=f)
            print(f'  - FLOPs / MACs: {s_flops} / {s_macs}', file=f)
        else:
            s_params = clever_format([params], "%.1f")
            print(f'  - Params: {s_params}', file=f)
        print(f'  - Image size: {dummy_input.shape[-1]} x {dummy_input.shape[-2]}', file=f)
        print(f'  - Tags Count: {len(df_tags)}', file=f)
        for category in sorted(set(df_tags['category'])):
            print(f'    - {titleize(d_category_names[category])} (#{category}) Tags Count: '
                  f'{len(df_tags[df_tags["category"] == category])}', file=f)
        print(f'', file=f)

        print(f'## Thresholds', file=f)
        print(f'', file=f)
        ths = []
        for item in df_th.to_dict('records'):
            ths.append({
                'Category': item['category'],
                'Name': item['name'],
                'Count': len(df_tags[df_tags['category'] == item['category']]),
                'Threshold': item['threshold'],
            })
        df_th_shown = pd.DataFrame(ths)
        print(df_th_shown.to_markdown(index=False), file=f)
        print(f'', file=f)

        print(f'## How to Use', file=f)
        print(f'', file=f)
        imgutils_version = str(vpip('dghs-imgutils')._actual_version)
        sample_input = dummy_image
        if min(sample_input.width, sample_input.height) > 640:
            r = min(sample_input.width, sample_input.height) / 640
            new_width = int(sample_input.width / r)
            new_height = int(sample_input.height / r)
            sample_input = sample_input.resize((new_width, new_height))
        sample_input_file = os.path.join(upload_dir, 'sample.webp')
        sample_input_relfile = hf_normpath(os.path.relpath(sample_input_file, upload_dir))
        sample_input.save(sample_input_file)
        sample_input_url = hf_hub_url(repo_id=hf_repo, repo_type='model', filename=sample_input_relfile)
        sample_input_page_url = hf_hub_repo_file_url(repo_id=hf_repo, repo_type='model', path=sample_input_relfile)

        print(f'We provided a sample image for our code samples, '
              f'you can find it [here]({sample_input_page_url}).', file=f)
        print(f'', file=f)

        print(f'Install [dghs-imgutils](https://github.com/deepghs/imgutils) with the following command', file=f)
        print(f'', file=f)
        print(f'```shell', file=f)
        print(f'pip install \'dghs-imgutils>={imgutils_version}\' torch huggingface_hub timm pillow pandas', file=f)
        print(f'```', file=f)
        print(f'', file=f)

        print(f'You can use function `get_pixai_tags` to tag your image. '
              f'For more details of this function, see [documentation of imgutils.tagging.pixai]'
              f'(https://dghs-imgutils.deepghs.org/main/api_doc/tagging/pixai.html).', file=f)
        print(f'', file=f)

        matching = re.fullmatch(r'^deepghs/pixai-tagger-(?P<version>[\s\S]+)-onnx$', hf_repo)
        model_name = matching.group('version') if matching else hf_repo
        print(f'```python', file=f)
        print(f'from imgutils.tagging import get_pixai_tags', file=f)
        print(f'', file=f)

        cate_names = tuple((cate_name for _, cate_name in sorted(d_category_names.items())))
        fmt_names = tuple([*cate_names, 'ips', 'ips_mapping'])
        var_names = tuple(map(underscore, fmt_names))
        print(f'{", ".join(var_names)} = get_pixai_tags(', file=f)
        print(f'    {sample_input_url!r},', file=f)
        print(f'    model_name={model_name!r},', file=f)
        print(f'    fmt={fmt_names!r},', file=f)
        print(f')', file=f)
        print(f'', file=f)

        if dst_repo and get_hf_client().repo_exists(repo_id=dst_repo, repo_type='model'):
            try:
                var_values = get_pixai_tags(sample_input_file, model_name=model_name, fmt=fmt_names)
            except Exception as err:
                logging.warning(f'Unable to run live sample against {dst_repo!r}: {err!r}')
            else:
                for varname, fmtname, varvalue in zip(var_names, fmt_names, var_values):
                    print(f'print({varname})', file=f)
                    print(indent(
                        pformat(varvalue, sort_dicts=False),
                        prefix='# ',
                    ), file=f)
                    print(f'', file=f)
        print(f'```', file=f)
        print(f'', file=f)


def sync(src_repo: str, dst_repo: str, no_optimize: bool = False, show_current_results: bool = False):
    hf_client = get_hf_client()
    if not hf_client.repo_exists(repo_id=dst_repo, repo_type='model'):
        hf_client.create_repo(repo_id=dst_repo, repo_type='model', private=True)

    with TemporaryDirectory() as upload_dir:
        export(src_repo=src_repo, export_dir=upload_dir, dst_repo=dst_repo, no_optimize=no_optimize)
        upload_directory_as_directory(
            repo_id=dst_repo,
            repo_type='model',
            local_directory=upload_dir,
            path_in_repo='.',
            message=f'Upload ONNX export of model {src_repo!r}',
            clear=True,
        )


if __name__ == '__main__':
    logging.try_init_root(logging.INFO)
    parser = argparse.ArgumentParser(description='Export PixAI tagger (v0.9 / v1.x) to ONNX.')
    parser.add_argument('--src-repo', default='pixai-labs/pixai-tagger-v0.9', help='Source HF repository.')
    parser.add_argument('--dst-repo', default=None, help='Destination HF repository for ONNX model.')
    parser.add_argument('--export-dir', default=None,
                        help='Local directory to export files into (skips uploading when set).')
    parser.add_argument('--no-optimize', action='store_true', help='Skip ONNX optimization.')
    parser.add_argument('--no-enrich-tags', action='store_true',
                        help='Skip Danbooru tag metadata enrichment (offline-friendly).')
    parser.add_argument('--no-profile', action='store_true', help='Skip FLOPs profiling.')
    args = parser.parse_args()

    dst_repo = args.dst_repo
    if dst_repo is None and args.src_repo.startswith('pixai-labs/'):
        dst_repo = args.src_repo.replace('pixai-labs/', 'deepghs/', 1) + '-onnx'

    if args.export_dir:
        export(
            src_repo=args.src_repo,
            export_dir=args.export_dir,
            dst_repo=dst_repo,
            no_optimize=args.no_optimize,
            enrich_tags=not args.no_enrich_tags,
            profile_model=not args.no_profile,
        )
    else:
        sync(
            src_repo=args.src_repo,
            dst_repo=dst_repo,
            no_optimize=args.no_optimize,
        )
