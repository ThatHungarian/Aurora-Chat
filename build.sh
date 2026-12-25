#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
HERE="$ROOT/app"
BT="${AURORA_BUILD_TOOLS:-/c/Android/sdk/build-tools/37.0.0}"
AJAR="${AURORA_ANDROID_JAR:-/c/Android/sdk/platforms/android-37.2/android.jar}"
JDK="${AURORA_JDK:-/c/Program Files/Java/jdk-24}"
AARX="${AURORA_AARX:-$ROOT/_work/aarx}"
OUT="$ROOT/_work/appbuild"
rm -rf "$OUT"; mkdir -p "$OUT/classes" "$OUT/dex" "$OUT/pkg/lib/arm64-v8a" "$OUT/gen" "$ROOT/build"
mkdir -p "$OUT/res-src"
cp -r "$HERE"/res/mipmap-* "$OUT/res-src/"
"$BT/aapt2.exe" compile --dir "$OUT/res-src" -o "$OUT/res.zip"
"$BT/aapt2.exe" link -o "$OUT/base.apk" -I "$AJAR" --manifest "$HERE/AndroidManifest.xml" --java "$OUT/gen" --min-sdk-version 29 --target-sdk-version 36 "$OUT/res.zip"
CP="$(cygpath -m "$AARX/bridge/classes.jar");$(cygpath -m "$AARX/tflite/classes.jar");$(cygpath -m "$AARX/api/classes.jar");$(cygpath -m "$AJAR")"
find "$HERE/src" "$OUT/gen" -name '*.java' -print0 | while IFS= read -r -d '' f; do printf '"%s"\n' "$(cygpath -m "$f")"; done > "$OUT/sources.txt"
"$JDK/bin/javac.exe" -encoding UTF-8 --release 11 -cp "$CP" -d "$OUT/classes" @"$OUT/sources.txt"
mapfile -t CLASSES < <(find "$OUT/classes" -name '*.class' -print0 | xargs -0 -n1 cygpath -m)
"$BT/d8.bat" --lib "$(cygpath -m "$AJAR")" --min-api 29 --output "$OUT/dex" "${CLASSES[@]}" "$(cygpath -m "$AARX/bridge/classes.jar")" "$(cygpath -m "$AARX/tflite/classes.jar")" "$(cygpath -m "$AARX/api/classes.jar")"
cp "$OUT/base.apk" "$OUT/unaligned.apk"
cp "$OUT/dex/classes.dex" "$OUT/pkg/classes.dex"
# ---- native aurora engine (arm64) ----
NDK="${AURORA_NDK:-${ANDROID_NDK_HOME:-$HOME/Downloads/android-ndk-r27c/android-ndk-r27c}}"
CLANG="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android29-clang++.cmd"
mkdir -p "$OUT/pkg/lib/arm64-v8a"
SYSROOT="$NDK/toolchains/llvm/prebuilt/windows-x86_64/sysroot"
# Link libc++ statically so libaurora.so is self-contained.
"$CLANG" --sysroot="$SYSROOT" -O3 -fno-math-errno -fno-trapping-math -fomit-frame-pointer -std=c++17 -shared -fPIC -static-libstdc++   "app/src/native/aurora_engine.cpp" "app/src/native/aurora_jni.cpp"   -o "$OUT/pkg/lib/arm64-v8a/libaurora.so"   -llog -landroid 2>&1 | tail -20
ls -l "$OUT/pkg/lib/arm64-v8a/libaurora.so"
cp "$AARX/tflite/jni/arm64-v8a/libtensorflowlite_jni.so" "$OUT/pkg/lib/arm64-v8a/"
cp "$AARX/bridge/jni/arm64-v8a/libtensorflowlite_neuron_jni.so" "$OUT/pkg/lib/arm64-v8a/"
python - "$(cygpath -m "$OUT/pkg")" "$(cygpath -m "$HERE/assets")" "$(cygpath -m "$OUT/unaligned.apk")" <<'PYZIP'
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
PYZIP
"$BT/zipalign.exe" -f -p 4 "$OUT/unaligned.apk" "$OUT/aligned.apk"
PROPS="$ROOT/keystore.properties"
prop() {
  [ -f "$PROPS" ] || return 0
  grep -E "^[[:space:]]*$1[[:space:]]*=" "$PROPS" | tail -n 1 | cut -d= -f2- | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
}
KS="${AURORA_KEYSTORE:-$(prop storeFile)}"
KSPASS="${AURORA_KEYSTORE_PASS:-$(prop storePassword)}"
KSALIAS="${AURORA_KEY_ALIAS:-$(prop keyAlias)}"
KEYPASS="${AURORA_KEY_PASS:-$(prop keyPassword)}"

if [ -z "$KS" ]; then
  KS="$ROOT/_work/signing/debug.keystore"
  KSPASS="android"; KEYPASS="android"; KSALIAS="androiddebugkey"
  if [ ! -f "$KS" ]; then
    mkdir -p "$(dirname "$KS")"
    "$JDK/bin/keytool.exe" -genkeypair -keystore "$KS" -storepass "$KSPASS" -keypass "$KEYPASS" -alias "$KSALIAS" -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Debug,O=Aurora,C=US" >/dev/null 2>&1
  fi
  echo "Signing with local debug key (no keystore.properties configured)"
else
  if [ ! -f "$KS" ]; then echo "Signing keystore not found: $KS" >&2; exit 1; fi
  if [ -z "$KSPASS" ]; then echo "Missing keystore password (storePassword / AURORA_KEYSTORE_PASS)" >&2; exit 1; fi
  if [ -z "$KSALIAS" ]; then KSALIAS="aurora"; fi
  if [ -z "$KEYPASS" ]; then KEYPASS="$KSPASS"; fi
  echo "Signing release build with keystore: $KS (alias $KSALIAS)"
fi

"$BT/apksigner.bat" sign --ks "$KS" --ks-pass "pass:$KSPASS" --key-pass "pass:$KEYPASS" --ks-key-alias "$KSALIAS" --out "$ROOT/build/aurora.apk" "$OUT/aligned.apk"
ls -l "$ROOT/build/aurora.apk"
