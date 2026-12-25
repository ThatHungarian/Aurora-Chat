# PowerShell equivalent of build.sh (used because Git Bash is not installed).
# Builds build/aurora.apk with the native aurora engine statically linked against libc++.
param(
    [string]$Root = $PSScriptRoot
)
# Native tools write informational messages to stderr; rely on explicit $LASTEXITCODE checks.
$ErrorActionPreference = 'Continue'
$HERE = Join-Path $Root 'app'
$BT = if ($env:AURORA_BUILD_TOOLS) { $env:AURORA_BUILD_TOOLS } else { 'C:\Android\sdk\build-tools\37.0.0' }
$AJAR = if ($env:AURORA_ANDROID_JAR) { $env:AURORA_ANDROID_JAR } else { 'C:\Android\sdk\platforms\android-37.2\android.jar' }
$JDK = if ($env:AURORA_JDK) { $env:AURORA_JDK } else { Join-Path $env:ProgramFiles 'Java\jdk-24' }
$AARX = if ($env:AURORA_AARX) { $env:AURORA_AARX } else { Join-Path $Root '_work\aarx' }
$OUT = Join-Path $Root '_work\appbuild'
if (Test-Path $OUT) { Remove-Item -Recurse -Force $OUT }
New-Item -ItemType Directory -Force -Path "$OUT\classes", "$OUT\dex", "$OUT\pkg\lib\arm64-v8a", "$OUT\gen", "$OUT\res-src", "$Root\build" | Out-Null

Copy-Item -Recurse "$HERE\res\mipmap-*" "$OUT\res-src\"
& "$BT\aapt2.exe" compile --dir "$OUT\res-src" -o "$OUT\res.zip"
if ($LASTEXITCODE -ne 0) { throw 'aapt2 compile failed' }
& "$BT\aapt2.exe" link -o "$OUT\base.apk" -I $AJAR --manifest "$HERE\AndroidManifest.xml" --java "$OUT\gen" --min-sdk-version 29 --target-sdk-version 36 "$OUT\res.zip"
if ($LASTEXITCODE -ne 0) { throw 'aapt2 link failed' }

$CP = "$AARX\bridge\classes.jar;$AARX\tflite\classes.jar;$AARX\api\classes.jar;$AJAR"
$srcFiles = @(Get-ChildItem -Recurse -Path "$HERE\src", "$OUT\gen" -Filter *.java | ForEach-Object { $_.FullName })
& "$JDK\bin\javac.exe" -encoding UTF-8 --release 11 -cp $CP -d "$OUT\classes" @srcFiles
if ($LASTEXITCODE -ne 0) { throw 'javac failed' }

$classFiles = @(Get-ChildItem -Recurse -Path "$OUT\classes" -Filter *.class | ForEach-Object { $_.FullName })
& "$BT\d8.bat" --lib $AJAR --min-api 29 --output "$OUT\dex" @classFiles "$AARX\bridge\classes.jar" "$AARX\tflite\classes.jar" "$AARX\api\classes.jar"
if ($LASTEXITCODE -ne 0) { throw 'd8 failed' }

Copy-Item "$OUT\base.apk" "$OUT\unaligned.apk"
Copy-Item "$OUT\dex\classes.dex" "$OUT\pkg\classes.dex"

# ---- native aurora engine (arm64), statically linked libc++ so no libc++_shared.so dependency ----
$NDK = if ($env:AURORA_NDK) { $env:AURORA_NDK } elseif ($env:ANDROID_NDK_HOME) { $env:ANDROID_NDK_HOME } else { Join-Path $env:USERPROFILE 'Downloads\android-ndk-r27c\android-ndk-r27c' }
$CLANG = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang++.cmd"
$SYSROOT = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\sysroot"
& $CLANG --sysroot=$SYSROOT -O3 -fno-math-errno -fno-trapping-math -fomit-frame-pointer -std=c++17 -shared -fPIC -static-libstdc++ `
    "$HERE\src\native\aurora_engine.cpp" "$HERE\src\native\aurora_jni.cpp" `
    -o "$OUT\pkg\lib\arm64-v8a\libaurora.so" -llog -landroid
if ($LASTEXITCODE -ne 0) { throw 'native build failed' }
Get-Item "$OUT\pkg\lib\arm64-v8a\libaurora.so" | Select-Object Name, Length

Copy-Item "$AARX\tflite\jni\arm64-v8a\libtensorflowlite_jni.so" "$OUT\pkg\lib\arm64-v8a\"
Copy-Item "$AARX\bridge\jni\arm64-v8a\libtensorflowlite_neuron_jni.so" "$OUT\pkg\lib\arm64-v8a\"

$packPy = @'
import sys, os, zipfile
pkg, assets, out = sys.argv[1], sys.argv[2], sys.argv[3]
with zipfile.ZipFile(out, "a") as z:
    for root, dirs, files in os.walk(pkg):
        for f in files:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, pkg).replace(os.sep, "/"), compress_type=zipfile.ZIP_DEFLATED)
    for root, dirs, files in os.walk(assets):
        for f in files:
            full = os.path.join(root, f)
            rel = "assets/" + os.path.relpath(full, assets).replace(os.sep, "/")
            z.write(full, rel, compress_type=zipfile.ZIP_STORED)
'@
Set-Content -Path "$OUT\pack.py" -Value $packPy -Encoding ASCII
& python "$OUT\pack.py" "$OUT\pkg" "$HERE\assets" "$OUT\unaligned.apk"
if ($LASTEXITCODE -ne 0) { throw 'packaging failed' }

& "$BT\zipalign.exe" -f -p 4 "$OUT\unaligned.apk" "$OUT\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw 'zipalign failed' }

$props = @{}
$propsPath = Join-Path $Root 'keystore.properties'
if (Test-Path $propsPath) {
    foreach ($line in Get-Content $propsPath) {
        $t = $line.Trim()
        if (!$t -or $t.StartsWith('#')) { continue }
        $i = $t.IndexOf('=')
        if ($i -gt 0) { $props[$t.Substring(0, $i).Trim()] = $t.Substring($i + 1).Trim() }
    }
}
$KS = if ($env:AURORA_KEYSTORE) { $env:AURORA_KEYSTORE } elseif ($props.ContainsKey('storeFile')) { $props['storeFile'] } else { '' }
$KSPASS = if ($env:AURORA_KEYSTORE_PASS) { $env:AURORA_KEYSTORE_PASS } elseif ($props.ContainsKey('storePassword')) { $props['storePassword'] } else { '' }
$KSALIAS = if ($env:AURORA_KEY_ALIAS) { $env:AURORA_KEY_ALIAS } elseif ($props.ContainsKey('keyAlias')) { $props['keyAlias'] } else { '' }
$KEYPASS = if ($env:AURORA_KEY_PASS) { $env:AURORA_KEY_PASS } elseif ($props.ContainsKey('keyPassword')) { $props['keyPassword'] } else { '' }

if (!$KS) {
    $KS = Join-Path $Root '_work\signing\debug.keystore'
    $KSPASS = 'android'; $KEYPASS = 'android'; $KSALIAS = 'androiddebugkey'
    if (!(Test-Path $KS)) {
        New-Item -ItemType Directory -Force -Path (Split-Path $KS) | Out-Null
        & "$JDK\bin\keytool.exe" -genkeypair -keystore $KS -storepass $KSPASS -keypass $KEYPASS -alias $KSALIAS -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Debug,O=Aurora,C=US" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'keytool failed' }
    }
    Write-Host 'Signing with local debug key (no keystore.properties configured)'
} else {
    if (!(Test-Path $KS)) { throw "Signing keystore not found: $KS" }
    if (!$KSPASS) { throw 'Missing keystore password (storePassword / AURORA_KEYSTORE_PASS)' }
    if (!$KSALIAS) { $KSALIAS = 'aurora' }
    if (!$KEYPASS) { $KEYPASS = $KSPASS }
    Write-Host "Signing release build with keystore: $KS (alias $KSALIAS)"
}

& "$BT\apksigner.bat" sign --ks $KS --ks-pass "pass:$KSPASS" --key-pass "pass:$KEYPASS" --ks-key-alias $KSALIAS --out "$Root\build\aurora.apk" "$OUT\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw 'apksigner failed' }
Get-Item "$Root\build\aurora.apk" | Select-Object FullName, Length
