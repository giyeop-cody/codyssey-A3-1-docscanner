#!/usr/bin/env bash
# AGP·androidx·Google Maven 없이 APK 를 만든다 (Ubuntu 패키지 도구 + Maven Central 만 사용).
#   apt-get install -y aapt apksigner zipalign dalvik-exchange android-sdk-platform-23 openjdk-17-jdk-headless
# 사용: ./build_apk.sh [작업폴더]   -> 작업폴더/docscan-plain.apk
#   ABIS="arm64-v8a armeabi-v7a x86_64" 로 넣을 네이티브 라이브러리를 고른다.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID="$HERE/.."
W="${1:-$HERE/build}"; mkdir -p "$W"; W="$(cd "$W" && pwd)"
ABIS="${ABIS:-arm64-v8a armeabi-v7a x86_64}"
PLATFORM="${PLATFORM:-/usr/lib/android-sdk/platforms/android-23/android.jar}"
CV=5.1.0
M2=https://repo1.maven.org/maven2/org/opencv/opencv/$CV
GC=/root/.gradle/caches/modules-2/files-2.1
KV=2.0.21

jar_of() { find "$GC/$1" -name "*.jar" ! -name "*sources*" 2>/dev/null | sort | tail -1; }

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
KCP="$(for a in org.jetbrains.kotlin/kotlin-compiler-embeddable org.jetbrains.kotlin/kotlin-stdlib org.jetbrains.kotlin/kotlin-script-runtime \
  org.jetbrains.kotlin/kotlin-reflect org.jetbrains.kotlin/kotlin-daemon-embeddable org.jetbrains.intellij.deps/trove4j \
  org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm org.jetbrains/annotations; do jar_of $a; done | paste -sd:)"
STDLIB="$(find "$GC/org.jetbrains.kotlin/kotlin-stdlib/$KV" -name "kotlin-stdlib-$KV.jar")"
java -cp "$KCP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-jdk -no-stdlib -no-reflect -jvm-target 1.8 \
  -Xlambdas=class -Xsam-conversions=class -Xstring-concat=inline -nowarn \
  -classpath "$PLATFORM:$STDLIB:$W/cv8:$W/classes" -d classes \
  "$ANDROID/core/src/main/kotlin" "$ANDROID/core/src/cv5/kotlin" \
  "$ANDROID/app/src/main/kotlin/com/codyssey/docscan/app/QuadEditView.kt" "$HERE/src"

# 4) dex (앱 + OpenCV + Kotlin 표준 라이브러리; module-info 와 Java 9+ 판은 뺀다)
rm -rf stdlib && mkdir stdlib && (cd stdlib && unzip -q "$STDLIB" -x "META-INF/*")
dalvik-exchange --dex --min-sdk-version=26 --output=dex/classes.dex classes cv8 stdlib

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
out.close()
PY
zipalign -f -p 4 unaligned.apk aligned.apk

# 6) 서명 (디버그 키, 없으면 만든다)
[ -f debug.keystore ] || keytool -genkeypair -keystore debug.keystore -storepass android -keypass android -alias androiddebugkey \
  -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
apksigner sign --v2-signing-enabled true --v3-signing-enabled true --ks debug.keystore --ks-pass pass:android --key-pass pass:android --out docscan-plain.apk aligned.apk
apksigner verify --verbose docscan-plain.apk | head -5
aapt dump badging docscan-plain.apk | head -3
ls -la docscan-plain.apk
