"""Check/apply the tested Eagle compatibility changes for Transformers 4.57.6.

Run inside the existing Arena container. No packages or weights are downloaded.
Original dependency source is backed up before applying any change.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path


ROOT = Path('/workspaces/isaaclab_arena/submodules/Isaac-GR00T/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2')


def replace_once(source: str, before: str, after: str) -> str:
    if after in source and (before in after or before not in source):
        return source
    if source.count(before) != 1:
        raise ValueError(f'Unrecognized Eagle source; expected one occurrence of {before!r}')
    return source.replace(before, after, 1)


def prepare(name: str, source: str) -> str:
    if name == 'processing_eagle3_vl.py':
        source = replace_once(source,
            'from transformers.image_utils import ImageInput, VideoInput, get_image_size, to_numpy_array',
            'from transformers.image_utils import ImageInput, get_image_size, to_numpy_array\nfrom transformers.video_utils import VideoInput')
        before = '        unused_kwargs = cls.validate_init_kwargs(processor_config=processor_dict, valid_kwargs=cls.valid_kwargs)'
        source = replace_once(source, before,
            before + '\n        if isinstance(unused_kwargs, tuple):\n            unused_kwargs = unused_kwargs[0]')
    elif name == 'modeling_eagle3_vl.py':
        source = replace_once(source, '        std = self.config.initializer_range',
            '        std = getattr(self.config, "initializer_range", self.config.text_config.initializer_range)')
    elif name == 'image_processing_eagle3_vl_fast.py':
        source = replace_once(source,
            '    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING,\n    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING_PREPROCESS,\n    BaseImageProcessorFast,',
            '    BaseImageProcessorFast,')
        source = replace_once(source, '    VideoInput,\n    PILImageResampling,', '    PILImageResampling,')
        source = replace_once(source, '    make_batched_videos,\n    validate_kwargs', '    validate_kwargs')
        source = replace_once(source, 'from transformers.processing_utils import Unpack',
            'from transformers.video_utils import VideoInput, make_batched_videos\nfrom transformers.processing_utils import Unpack\n\n# Documentation constants removed in Transformers 4.57.\nBASE_IMAGE_PROCESSOR_FAST_DOCSTRING = ""\nBASE_IMAGE_PROCESSOR_FAST_DOCSTRING_PREPROCESS = ""')
        source = replace_once(source, '        images: ImageInput,\n    ) -> ImageInput:',
            '        images: ImageInput,\n        expected_ndims: int = 3,\n    ) -> ImageInput:')
        if 'self._prepare_input_images(' in source:
            if source.count('self._prepare_input_images(') != 2:
                raise ValueError('Unexpected image/video preparation calls')
            source = source.replace('self._prepare_input_images(', 'self._prepare_image_like_inputs(')
        elif source.count('self._prepare_image_like_inputs(') != 2:
            raise ValueError('Image preparation calls not found')
        before = '''        resample = kwargs.pop("resample")
        kwargs["interpolation"] = (
            pil_torch_interpolation_mapping[resample] if isinstance(resample, (PILImageResampling, int)) else resample
        )'''
        after = '''        if "resample" in kwargs:
            resample = kwargs.pop("resample")
            kwargs["interpolation"] = (
                pil_torch_interpolation_mapping[resample] if isinstance(resample, (PILImageResampling, int)) else resample
            )'''
        source = replace_once(source, before, after)
        source = replace_once(source, 'kwargs.pop("default_to_square")', 'kwargs.pop("default_to_square", None)')
        before = '        kwargs.pop("data_format")'
        source = replace_once(source, before, before + '''
        # New base-class options are not used by this frozen Eagle processor.
        for name in ("pad_size", "disable_grouping"):
            value = kwargs.pop(name, None)
            if value not in (None, False):
                raise ValueError(f"Unsupported Eagle preprocessing option: {name}={value}")''')
        source = replace_once(source, 'group_images_by_shape(images)',
            'group_images_by_shape(images, disable_grouping=False)')
    else:
        raise ValueError(name)
    ast.parse(source)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--apply', action='store_true', help='Apply with a source backup; default only checks.')
    args = parser.parse_args()
    version = importlib.metadata.version('transformers')
    if version != '4.57.6':
        raise SystemExit(f'Transformers {version}: this repair is validated only for 4.57.6; no files changed.')
    names = ['processing_eagle3_vl.py', 'image_processing_eagle3_vl_fast.py', 'modeling_eagle3_vl.py']
    originals = {name: (args.root / name).read_text() for name in names}
    prepared = {name: prepare(name, text) for name, text in originals.items()}
    changed = [name for name in names if prepared[name] != originals[name]]
    report = {'transformers': version, 'root': str(args.root), 'changed_files': changed, 'applied': False}
    if args.apply and changed:
        backup = args.root / '.factory-compat-4.57.6'
        backup.mkdir(exist_ok=True)
        for name in changed:
            digest = hashlib.sha256(originals[name].encode()).hexdigest()
            target = backup / (name + '.' + digest + '.original')
            if not target.exists():
                target.write_text(originals[name])
        written = []
        try:
            for name in changed:
                (args.root / name).write_text(prepared[name])
                written.append(name)
        except Exception:
            for name in written:
                (args.root / name).write_text(originals[name])
            raise
        report['applied'] = True
        report['backup'] = str(backup)
        report['sha256'] = {name: hashlib.sha256(prepared[name].encode()).hexdigest() for name in names}
        (backup / 'last_apply.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
