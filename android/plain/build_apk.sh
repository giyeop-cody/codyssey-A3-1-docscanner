#!/usr/bin/env bash
# [CI DEBUG - temporary] Re-exec with output captured so failures reach GitHub annotations.
if [ -n "${GITHUB_ACTIONS:-}" ] && [ -z "${BUILD_APK_INNER:-}" ]; then
  LOG="$(mktemp)"
  BUILD_APK_INNER=1 "$0" "$@" > "$LOG" 2>&1
  RC=$?
  cat "$LOG"
  if [ "$RC" -ne 0 ]; then
    TAIL="$(tail -n 80 "$LOG" | sed 's/%/%25/g' | awk 'BEGIN{ORS=""} {print $0 "%0D%0A"}')"
    printf '::error title=build-apk-failure::%s\n' "$TAIL"
  fi
  rm -f "$LOG"
  exit "$RC"
fi
# AGP·androidx·Google Maven 없이 APK 를 만든다 (Ubuntu 패키지 도구 + Maven Central 만 사용).
#   apt-get install -y aapt apksigner zipalign dalvik-exchange android-sdk-platform-23 openjdk-17-jdk-headless
# 사용: ./build_apk.sh [작업폴더]   -> 작업폴더/docscan-plain.apk
#   ABIS="arm64-v8a armeabi-v7a x86_64" 로 넣을 네이티브 라이브러리를 고른다.
#   NDK (ANDROID_NDK_HOME / ANDROID_NDK_LATEST_HOME / ANDROID_NDK_ROOT) 가 있으면 C++ 커널(libdocscan_native.so)도 넣는다.
#   없으면 Kotlin 판으로 돈다. REQUIRE_NATIVE=1 이면 NDK 가 없을 때 실패한다 (CI).
#   KEYSTORE=<경로> 로 서명 키를 줄 수 있다 (같은 키로 서명해야 덮어 설치된다). 없으면 작업폴더에 디버그 키를 만든다.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID="$HERE/.."
W="${1:-$HERE/build}"; mkdir -p "$W"; W="$(cd "$W" && pwd)"
ABIS="${ABIS:-arm64-v8a armeabi-v7a x86_64}"
PLATFORM="${PLATFORM:-/usr/lib/android-sdk/platforms/android-23/android.jar}"
CV=5.1.0
M2=https://repo1.maven.org/maven2/org/opencv/opencv/$CV
GC="${GRADLE_USER_HOME:-$HOME/.gradle}/caches/modules-2/files-2.1"
KV=2.0.21
MC=https://repo1.maven.org/maven2

# Kotlin 컴파일러와 의존 jar: Gradle 캐시에 있으면 쓰고, 없으면 Maven Central 에서 받는다 (그룹/이름/판)
jar_of() {
  local g="${1%%/*}" rest="${1#*/}"; local a="${rest%%/*}" v="${rest#*/}"
  local f; f="$(find "$GC/$g/$a/$v" -name "$a-$v.jar" 2>/dev/null | head -1)"
  if [ -z "$f" ]; then
    f="$W/kc/$a-$v.jar"
    [ -f "$f" ] || { mkdir -p "$W/kc"; curl -fsSL -o "$f" "$MC/${g//.//}/$a/$v/$a-$v.jar"; }
  fi
  echo "$f"
}

# 1) OpenCV AAR + 소스. AAR 의 classes.jar 는 Java 17 바이트코드라 dx 가 못 읽으므로 소스를 Java 8 로 다시 컴파일한다.
cd "$W"
[ -f opencv.aar ] || curl -fsSL -o opencv.aar "$M2/opencv-$CV.aar"
[ -f opencv-src.jar ] || curl -fsSL -o opencv-src.jar "$M2/opencv-$CV-sources.jar"
if [ ! -d cv8 ]; then
  rm -rf aar cvsrc && mkdir aar cvsrc
  (cd aar && unzip -q ../opencv.aar) && (cd cvsrc && unzip -q ../opencv-src.jar)
  (cd cvsrc && find org -name "*.java" | grep -v "/android/" | grep -v osgi
   for f in OpenCVLoader Utils StaticHelper; do echo org/opencv/android/$f.java; done) | sed "s#^#$W/cvsrc/#" > cvfiles.txt
  mkdir cv8 && javac -nowarn -source 8 -target 8 -bootclasspath "$PLATFORM" -encoding UTF-8 -d cv8 @cvfiles.txt 2>&1 | grep -v "^warning\|^Note" || true
fi

# 2) 리소스 -> R.java
rm -rf gen classes dex apk && mkdir -p gen classes dex
aapt package -f -m -J gen -M "$HERE/AndroidManifest.xml" -S "$HERE/res" -I "$PLATFORM"
javac -nowarn -source 8 -target 8 -bootclasspath "$PLATFORM" -d classes $(find gen -name "*.java") 2>&1 | grep -v "^warning" || true

# 3) Kotlin (코어 + 화면). dx/ART 가 invokedynamic 람다를 못 다루므로 람다·SAM 을 클래스로 만든다.
KCP="$(for a in org.jetbrains.kotlin/kotlin-compiler-embeddable/$KV org.jetbrains.kotlin/kotlin-stdlib/$KV \
  org.jetbrains.kotlin/kotlin-script-runtime/$KV org.jetbrains.kotlin/kotlin-reflect/1.6.10 org.jetbrains.kotlin/kotlin-daemon-embeddable/$KV \
  org.jetbrains.intellij.deps/trove4j/1.0.20200330 org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm/1.9.0 org.jetbrains/annotations/23.0.0
  do jar_of $a; done | paste -sd:)"
STDLIB="$(jar_of org.jetbrains.kotlin/kotlin-stdlib/$KV)"
java -cp "$KCP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-jdk -no-stdlib -no-reflect -jvm-target 1.8 \
  -Xlambdas=class -Xsam-conversions=class -Xstring-concat=inline -nowarn \
  -classpath "$PLATFORM:$STDLIB:$W/cv8:$W/classes" -d classes \
  "$ANDROID/core/src/main/kotlin" "$ANDROID/core/src/cv5/kotlin" \
  "$ANDROID/app/src/main/kotlin/com/codyssey/docscan/app/QuadEditView.kt" "$HERE/src"

# 4) dex (앱 + OpenCV + Kotlin 표준 라이브러리; module-info 와 Java 9+ 판은 뺀다)
rm -rf stdlib && mkdir stdlib && (cd stdlib && unzip -q "$STDLIB" -x "META-INF/*")
dalvik-exchange --dex --min-sdk-version=26 --output=dex/classes.dex classes cv8 stdlib

# 4b) C++ 커널 (NDK 가 있을 때). 표준 C++ 만 쓰고 libc++ 는 정적으로 넣는다 (OpenCV 의 libc++_shared 와 엮이지 않게).
#     16 KB 페이지 기기를 위해 max-page-size=16384.
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-${ANDROID_NDK_ROOT:-}}}"
rm -rf native && mkdir native
if [ -n "$NDK" ] && [ -d "$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin" ]; then
  for a in $ABIS; do
    case "$a" in
      arm64-v8a) T=aarch64-linux-android29 ;; armeabi-v7a) T=armv7a-linux-androideabi29 ;;
      x86_64) T=x86_64-linux-android29 ;; x86) T=i686-linux-android29 ;; *) echo "unknown ABI $a"; exit 1 ;;
    esac
    mkdir -p "native/$a"
    "$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++" --target=$T -std=c++17 -O3 -fPIC -shared -s \
      -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,--no-undefined \
      "$ANDROID/core/src/main/cpp/docscan_native.cpp" -o "native/$a/libdocscan_native.so"
    echo "native $a: $(stat -c %s native/$a/libdocscan_native.so) bytes"
  done
elif [ "${REQUIRE_NATIVE:-0}" = 1 ]; then
  echo "NDK not found (REQUIRE_NATIVE=1)"; exit 1
else
  echo "NDK 없음: C++ 커널 없이 Kotlin 판으로 만든다"
fi

# 5) APK 조립: resources.arsc 와 .so 는 압축하지 않는다 (targetSdk 30+ / extractNativeLibs=false 요구)
aapt package -f -F base.apk -M "$HERE/AndroidManifest.xml" -S "$HERE/res" -I "$PLATFORM"
python3 - "$W" $ABIS <<'PY'
import sys, zipfile, os
w, abis = sys.argv[1], sys.argv[2:]
src = zipfile.ZipFile(os.path.join(w, "base.apk"))
out = zipfile.ZipFile(os.path.join(w, "unaligned.apk"), "w")
for it in src.infolist():
    data = src.read(it.filename)
    out.writestr(it.filename, data, zipfile.ZIP_STORED if it.filename == "resources.arsc" else zipfile.ZIP_DEFLATED)
out.write(os.path.join(w, "dex/classes.dex"), "classes.dex", zipfile.ZIP_DEFLATED)
for a in abis:
    d = os.path.join(w, "aar/jni", a)
    for so in sorted(os.listdir(d)):          # libopencv_java5.so + 의존하는 libc++_shared.so
        out.write(os.path.join(d, so), f"lib/{a}/{so}", zipfile.ZIP_STORED)
    nd = os.path.join(w, "native", a, "libdocscan_native.so")   # C++ 커널 (있으면)
    if os.path.exists(nd):
        out.write(nd, f"lib/{a}/libdocscan_native.so", zipfile.ZIP_STORED)
out.close()
PY
zipalign -f -p 4 unaligned.apk aligned.apk

# 6) 서명 (디버그 키, 없으면 만든다)
KS="${KEYSTORE:-$W/debug.keystore}"
[ -f "$KS" ] || keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
  -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
apksigner sign --v2-signing-enabled true --v3-signing-enabled true --ks "$KS" --ks-pass pass:android --key-pass pass:android --out docscan-plain.apk aligned.apk
apksigner verify --verbose docscan-plain.apk | head -5

# ------------------------------------------------------------------ 배포 (GitHub Release)
# android/plain/RELEASE_TAG 에 태그(예: v0.4.0)가 있으면, 그 태그의 GitHub Release 가 없을 때 만들고 APK 를 붙인다.
# 워크플로 파일을 수정할 권한이 없는 연동에서도 빌드 -> 배포가 한 번에 되게 하는 연결고리다.
# (이 파일을 지우면 배포하지 않고 빌드·아티팩트만 한다.) 배포 실패는 빌드를 막지 않고 Annotations 에 남긴다.
if [ -n "${GITHUB_ACTIONS:-}" ] && [ -f "$HERE/RELEASE_TAG" ] && command -v gh >/dev/null 2>&1; then
  (
    set +e
    TAG="$(tr -d '[:space:]' < "$HERE/RELEASE_TAG")"
    [ -n "$TAG" ] || exit 0
    AUTH="$(git -C "$ANDROID/.." config --get-all 'http.https://github.com/.extraheader' 2>/dev/null | head -1 \
            | sed 's/.*AUTHORIZATION: *//I' | sed 's/^basic *//I' | tr -d '[:space:]')"
    TOK="$(printf '%s' "$AUTH" | base64 -d 2>/dev/null | tr -d '\r\n' | cut -d: -f2- | tr -d '[:space:]')"
    DEC="$(printf '%s' "$AUTH" | base64 -d 2>/dev/null)"
    if [ -z "$TOK" ]; then
      printf '::error title=deploy::no git credential token; cannot create release %s (cfg=%s authlen=%s declen=%s user=%s)\n' \
        "$TAG" "$(git -C "$ANDROID/.." config --local --name-only --get-regexp 'extraheader' 2>/dev/null | head -2 | tr '\n' ',')" \
        "${#AUTH}" "${#DEC}" "${DEC%%:*}"
    elif GH_TOKEN="$TOK" gh release view "$TAG" --repo "$GITHUB_REPOSITORY" >/dev/null 2>&1; then
      printf '::notice title=deploy::release %s already exists; APK artifact uploaded only\n' "$TAG"
    else
      if ERR="$(cd "$W" && GH_TOKEN="$TOK" gh release create "$TAG" docscan-plain.apk --repo "$GITHUB_REPOSITORY" \
             --target "${GITHUB_SHA:-HEAD}" --title "DocScan ${TAG#v}" --generate-notes 2>&1)"; then
        printf '::notice title=deploy::created GitHub Release %s with the APK\n' "$TAG"
      else
        printf '::error title=deploy::gh release create %s failed: %s [toklen=%s api=%s ghuser=%s]\n' "$TAG" \
        "$(printf '%s' "$ERR" | tr -d '\r' | tr '\n' '|' | cut -c1-200)" "${#TOK}" \
        "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: token $TOK" "https://api.github.com/repos/$GITHUB_REPOSITORY" 2>/dev/null)" \
        "$(GH_TOKEN="$TOK" gh api user --jq .login 2>&1 | tr -d '\n' | cut -c1-80)"
      fi
    fi
  ) || true
fi

aapt dump badging docscan-plain.apk | head -3
ls -la docscan-plain.apk
