"""Create readable, relative links to course data; never download or replace files."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
for relative in ('outputs', 'outputs/student', '.runtime_deps', '.runtime_deps/onnx', 'scenes', 'assets/signs'):
    folder=ROOT/relative
    folder.mkdir(parents=True,exist_ok=True)
    # The simulator's UID differs from the host user; it uses the host group.
    if folder.stat().st_uid == os.geteuid():
        folder.chmod(folder.stat().st_mode | 0o2070)
    if relative in ('scenes', 'assets/signs'):
        for item in folder.iterdir():
            if item.is_file() and item.stat().st_uid == os.geteuid():
                item.chmod(item.stat().st_mode | 0o060)
ALIASES={
 'models/groot_official':'../실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인/models/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000',
 'models/groot_adapted':'models/groot_factory_checkpoint1500',
 'models/pi05_adapted':'outputs/training/pi05_cube20_adaptation_v2_01/checkpoint',
 'data/groot':'course/data/g1_teacher82/dataset',
 'data/pi05':'outputs/training/cube20_demonstrations_v2_02',
 'calibration':'outputs/development/carton_calibration_grid_01',
 'map':'outputs/development/warehouse_survey_02/survey',
}
missing=[]
for alias,source in ALIASES.items():
    dest=ROOT/'course'/alias;src=ROOT/source
    # Update only our prior generated aliases; preserve user-selected targets.
    previous = {
        'models/groot_adapted':('outputs/student/reproduce_g1_01/selected_checkpoint',
                                'outputs/student/reproduce_g1_01/training/checkpoint',
                                'outputs/training/g1_factory_adaptation_07/checkpoint'),
        'data/groot':('outputs/training/g1_factory_adaptation_data_05',),
    }
    if (dest.is_symlink() and alias in previous and src.exists()
            and dest.resolve() in {(ROOT/p).resolve() for p in previous[alias]}):
        relative=os.path.relpath(src,dest.parent)
        temporary=dest.with_name(dest.name+'.new-link')
        if temporary.exists() or temporary.is_symlink():
            raise FileExistsError(temporary)
        temporary.symlink_to(relative,target_is_directory=True)
        temporary.replace(dest)
    if alias=='models/groot_adapted':
        if not src.is_dir():
            missing.append(alias);print('MISSING released checkpoint',str(src.relative_to(ROOT)));continue
        if dest.exists() and dest.resolve()!=src.resolve():
            print('PRESERVED existing alias',str(dest.relative_to(ROOT)),
                  '; default server uses',str(src.relative_to(ROOT)),
                  '; use --checkpoint for an intentional custom model');continue
    if dest.exists():
        print('READY',str(dest.relative_to(ROOT)), '->', os.readlink(dest) if dest.is_symlink() else '(directory)');continue
    if not src.exists():
        missing.append(alias);print('MISSING',str(dest.relative_to(ROOT)));continue
    if dest.is_symlink():
        missing.append(alias);print('BROKEN LINK',str(dest.relative_to(ROOT)));continue
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.symlink_to(os.path.relpath(src,dest.parent),target_is_directory=True)
    print('READY',str(dest.relative_to(ROOT)))
print('Keep the dataset image folders and metadata supplied with each course resource.')
raise SystemExit(1 if missing else 0)
