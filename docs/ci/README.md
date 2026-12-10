# 안드로이드 APK 배포 워크플로 (GitHub Actions)

이 폴더의 [`android-apk.yml`](android-apk.yml) 은 **빌드 + 배포(GitHub Release)** 를 함께 하는 워크플로다.
저장소의 `.github/workflows/android-apk.yml` 을 이 파일으로 바꾸면 된다.

## 하는 일

| 트리거 | 동작 |
|---|---|
| `android/**` 또는 워크플로 파일이 바뀐 브랜치 push / pull request | Kotlin 코어 테스트 + APK 빌드 → `docscan-apk` 아티팩트 |
| `v*` 태그 push (예: `v0.4.0`) | 빌드한 뒤 **GitHub Release** 를 만들고 `docscan-<버전>-arm64.apk` 를 첨부 |
| `workflow_dispatch` | 수동 빌드 |

## 왜 `.github/workflows/` 에 바로 넣지 않았나

이 저장소에 연결된 GitHub App 토큰에는 `workflows` 쓰기 권한이 없어서, 워크플로 파일을 push 하면
`refusing to allow a GitHub App to create or update workflow ... without workflows permission` 으로 거절된다.
그래서 워크플로 본문은 이 폴더에 두었고, 현재 `.github/workflows/android-apk.yml` 은 빌드만 하는 예전 판이다.

## 켜는 방법 (둘 중 하나)

1. **권한 추가 (권장)** — Arena 의 GitHub 연결에서 저장소 `codyssey-A3-1-docscanner` 에
   *Workflows: Read and write* 권한을 준 뒤, 이 파일을 `.github/workflows/android-apk.yml` 로 복사해 커밋·push 한다.
2. **수동 복사** — GitHub 웹에서 `.github/workflows/android-apk.yml` 을 이 파일 내용으로 바꿔 커밋한다
   (웹 편집은 토큰 권한과 무관하다).

## 지금 당장 배포하는 법 (워크플로 수정 권한이 없어도)

`android/plain/RELEASE_TAG` 에 태그를 적어 두면(예: `v0.4.0`), APK 빌드가 끝난 직후 `build_apk.sh` 가
그 태그의 **GitHub Release 가 없을 때 만들고 APK 를 붙인다**. 태그를 올리면 다음 빌드에서 새 판이 배포되고,
같은 태그면 이미 있는 Release 를 건드리지 않는다. 빌드 로그의 Annotations 에 `deploy` 결과가 남는다.

```bash
# 1) 판 번호를 정한다
echo v0.5.0 > android/plain/RELEASE_TAG
# 2) 커밋·push 하면 android/** 변경으로 워크플로가 돌고, 빌드 뒤 Release 가 만들어진다
git commit -am "release v0.5.0" && git push origin <branch>
```

**먼저 한 번만: 저장소 Settings → Actions → General → Workflow permissions →
"Read and write permissions" 를 켠다.** GitHub 의 기본값은 읽기 전용이라, 그대로면 빌드는 되지만
Release 를 만들 때 `HTTP 403: Resource not accessible by integration` 이 난다. 그때는 Annotations 에
`deploy` 경고로 그 방법이 적힌다(빌드는 실패하지 않고 APK 는 Artifacts 에 올라간다).

## 배포 흐름 (워크플로 파일을 교체한 뒤에는)

```bash
git tag v0.4.0 && git push origin v0.4.0
# -> build 잡: :core:test + build_apk.sh (arm64, NDK 필수) -> docscan-0.4-plain-arm64.apk
# -> release 잡: GitHub Release "DocScan 0.4.0" + APK 첨부 (이미 있으면 --clobber 로 덮어쓴다)
```

## 서명

저장소 Secrets 에 `APK_KEYSTORE_B64` (keystore 파일의 base64, 비밀번호 `android`, 별칭 `androiddebugkey`) 가 있으면
그 키로 서명한다. 없으면 실행마다 새 디버그 키로 서명하므로, 이전 판을 지우고 설치해야 한다.
