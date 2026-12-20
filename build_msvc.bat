@echo off
setlocal
cl /nologo /O2 /std:c17 /W4 /WX /c bitset_tu1_portable.c /Fobitset_tu1_portable.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /std:c17 /W4 /WX /arch:AVX2 /c bitset_tu2_avx2.c /Fobitset_tu2_avx2.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /std:c17 /W4 /WX /c bitset_bench.c /Fobitset_bench.obj
if errorlevel 1 exit /b 1
link /nologo /out:bitset_bench.exe bitset_tu1_portable.obj bitset_tu2_avx2.obj bitset_bench.obj
if errorlevel 1 exit /b 1
echo Build OK: bitset_bench.exe
bitset_bench.exe
