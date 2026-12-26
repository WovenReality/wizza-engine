@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
rem ==============================================================================
rem WIZZA ENGINE - EXPERIMENTAL AMD RADEON (HIP) BUILD FOR WINDOWS
rem ==============================================================================
rem Usage:   build-amd.cmd              Qwen4-35B-A3B
rem          build-amd.cmd flash_next   Qwen3.8-Flash-Next
rem
rem Needs Visual Studio 2022 Build Tools (C++ workload), CMake, Ninja and Python
rem 3.10+. ROCm is installed from AMD's wheels into .rocm-win (several GB). No
rem admin rights are needed and nothing outside this folder changes.
rem
rem Optional settings (environment variables):
rem   HIP_ARCHS      gfx1031 = RX 6700 XT (default), gfx1030 = RX 6800/6900,
rem                  gfx1100 = RX 7900, gfx1201 = RX 9070. Separate with ";".
rem   ROCM_VERSION   10.2.0a20260930
rem   ROCM_INDEX     https://nightly.repo.amd.com/rocm/whl-next/
rem ==============================================================================
set "GEO=%~1"
if not defined GEO set "GEO=q4_lite"
if not defined HIP_ARCHS set "HIP_ARCHS=gfx1031"
if not defined ROCM_VERSION set "ROCM_VERSION=10.2.0a20260930"
if not defined ROCM_INDEX set "ROCM_INDEX=https://nightly.repo.amd.com/rocm/whl-next/"
set "VENV=%~dp0.rocm-win"
set "BDIR=build-amd-%GEO%"
set "OUT=..\bin\amd"
set "NAME=wizza-engine"
if /I "%GEO%"=="flash_next" set "NAME=wizza-flashnext"

rem ---- 1. ROCm: compiler, HIP runtime and BLAS kernels for the chosen cards
if not exist "%VENV%\Scripts\python.exe" py -3 -m venv "%VENV%" || exit /b 1
set "EXTRAS=libraries,devel"
for %%A in (%HIP_ARCHS:;= %) do set "EXTRAS=!EXTRAS!,device-%%A"
set "WANT=%ROCM_VERSION% %EXTRAS%"
set "HAVE="
if exist "%VENV%\wizza-rocm.txt" set /p HAVE=<"%VENV%\wizza-rocm.txt"
if not "!HAVE!"=="!WANT!" (
  echo [WIZZA AMD] Installing ROCm %ROCM_VERSION% [!EXTRAS!]
  "%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --index-url "%ROCM_INDEX%" "rocm[!EXTRAS!]==%ROCM_VERSION%" || exit /b 1
  "%VENV%\Scripts\rocm-sdk.exe" init || exit /b 1
  >"%VENV%\wizza-rocm.txt" echo !WANT!
)
set "ROCM="
for /f "delims=" %%R in ('"%VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
if not exist "%ROCM%\lib\llvm\bin\clang++.exe" (echo ROCm has no compiler in "%ROCM%" & exit /b 1)
set "ROCM_F=%ROCM:\=/%"

rem ---- 2. Microsoft linker, C runtime and Windows SDK
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
if exist "%VSWHERE%" for /f "delims=" %%V in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
if not defined VS (echo Visual Studio Build Tools with the C++ workload are needed & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"

rem ---- 3. Build. ROCm's clang compiles the host code too, CMake requires it.
echo [WIZZA AMD] Geometry=%GEO%  HIP_ARCHS=%HIP_ARCHS%  BuildDir=%BDIR%
cmake -S engine -B "%BDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DWIZZA_ENABLE_HIP=ON "-DWIZZA_GEOMETRY=%GEO%" "-DCMAKE_HIP_ARCHITECTURES=%HIP_ARCHS%" ^
  "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
  "-DCMAKE_PREFIX_PATH=%ROCM_F%" "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode" || exit /b 1
cmake --build "%BDIR%" --target wizza wizza-device || exit /b 1

rem ---- 4. Install next to, never over, the NVIDIA engine. The HIP runtime DLLs sit
rem      beside the exe because Windows would otherwise pick the driver's copy.
if not exist "%OUT%" mkdir "%OUT%"
copy /Y "%BDIR%\wizza-engine.exe" "%OUT%\%NAME%.exe" >nul || exit /b 1
copy /Y "%BDIR%\wizza-device.exe" "%OUT%\wizza-device.exe" >nul || exit /b 1
for %%P in ("%ROCM%\bin\amdhip64_*.dll" "%ROCM%\bin\amd_comgr*.dll" "%ROCM%\bin\rocm_kpack.dll") do if exist "%%~P" copy /Y "%%~P" "%OUT%\" >nul
>"%OUT%\env.cmd" echo @set "PATH=%ROCM%\bin;%%PATH%%"
echo [WIZZA AMD] Installed %OUT%\%NAME%.exe
echo [WIZZA AMD] Cards this build can see:
"%OUT%\wizza-device.exe" --list-devices
exit /b 0
