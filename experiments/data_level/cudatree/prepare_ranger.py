"""Build upstream ranger with timers only, without the project's CUDA adapter."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import shutil
import re
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / 'build/ranger-source'
    upstream = ROOT / 'cpp_version'
    shutil.copytree(upstream, source, dirs_exist_ok=True, ignore=shutil.ignore_patterns("data_level", "build*"))
    # This checkout stores upstream symlinks as one-line relative-path files.
    for original in (upstream / 'src').rglob('*'):
        if original.is_file():
            content = original.read_text()
            if re.fullmatch(r'(\.\./)+[^\r\n]+\.(cpp|h)', content.strip()):
                target = (original.parent / content.strip()).resolve()
                shutil.copyfile(target, source / original.relative_to(upstream))
    path = source / 'src/Forest/Forest.cpp'
    code = path.read_text()
    code = code.replace('#include <math.h>', '#include <math.h>\n#include <iostream>\n#include <iomanip>')
    code = code.replace('  bool found_rounding_error = result->loadFromFile',
                        '  auto io_start = std::chrono::steady_clock::now();\n'
                        '  bool found_rounding_error = result->loadFromFile')
    code = code.replace('  if (found_rounding_error && verbose_out)',
                        '  std::cout << "BENCH_IO_SECONDS " << std::setprecision(12) << '
                        'std::chrono::duration<double>(std::chrono::steady_clock::now() - io_start).count() '
                        '<< std::endl;\n  if (found_rounding_error && verbose_out)')
    path.write_text(code)
    path = source / 'src/main.cpp'
    code = path.read_text()
    code = '#include <chrono>\n#include <iomanip>\n' + code
    code = code.replace('  forest->initCpp(', '  auto train_start = std::chrono::steady_clock::now();\n  forest->initCpp(')
    code = code.replace('  forest->run(true, !arg_handler.skipoob);',
                        '  auto grow_start = std::chrono::steady_clock::now();\n'
                        '  forest->run(true, !arg_handler.skipoob);\n'
                        '  auto train_end = std::chrono::steady_clock::now();\n'
                        '  std::cout << "BENCH_INIT_RUN_SECONDS " << std::setprecision(12) << '
                        'std::chrono::duration<double>(train_end-train_start).count() << std::endl;\n'
                        '  std::cout << "BENCH_GROW_SECONDS " << '
                        'std::chrono::duration<double>(train_end-grow_start).count() << std::endl;\n'
                        '  std::cout << "BENCH_TREES " << forest->getNumTrees() << std::endl;')
    path.write_text(code)
    prefix = Path(sys.prefix)
    build = HERE / 'build/ranger'
    subprocess.run([str(prefix/'bin/cmake'), '-S', str(source), '-B', str(build),
                    '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DCMAKE_BUILD_TYPE=Release',
                    '-DCMAKE_CXX_COMPILER='+str(prefix/'bin/x86_64-conda-linux-gnu-g++')], check=True)
    subprocess.run([str(prefix/'bin/cmake'), '--build', str(build), '--target', 'ranger-cli', '-j', '4'], check=True)


if __name__ == '__main__':
    main()
