# 시뮬레이션으로 배우는 Physical AI

엥지유니버스 강의의 1~6편 실습 코드입니다. **실습 매뉴얼은 강의에서 안내한 Google Drive의 `배포용(최종) → 05_실습매뉴얼` 폴더에서 제공합니다.**

처음에는 **실습_사전준비.pdf**에서 개인 PC 사양과 Brev 사용 방법을 확인하세요. 이후 해당 편의 실행매뉴얼 PDF를 열고, 모델·데이터·영상이 필요할 때는 **수강생_자료목록.pdf**를 참고하세요. 4편은 Cosmos·RynnBrain과 Gemini 매뉴얼로 나뉩니다.

## 실습 코드

- [실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인](%EC%8B%A4%EC%8A%B5%201%ED%8E%B8%20Unitree%20G1%EA%B3%BC%20Isaac%20Lab%EC%9C%BC%EB%A1%9C%20%EA%B2%BD%ED%97%98%ED%95%98%EB%8A%94%20Physical%20AI%20%ED%8C%8C%EC%9D%B4%ED%94%84%EB%9D%BC%EC%9D%B8/)
- [실습 2편 행동 정책과 학습 데이터 선택하기](%EC%8B%A4%EC%8A%B5%202%ED%8E%B8%20%ED%96%89%EB%8F%99%20%EC%A0%95%EC%B1%85%EA%B3%BC%20%ED%95%99%EC%8A%B5%20%EB%8D%B0%EC%9D%B4%ED%84%B0%20%EC%84%A0%ED%83%9D%ED%95%98%EA%B8%B0/)
- [실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기](%EC%8B%A4%EC%8A%B5%203%ED%8E%B8%20%EC%82%AC%EC%A0%84%ED%95%99%EC%8A%B5%20%EB%AA%A8%EB%8D%B8%EC%9D%84%20%EB%82%B4%20%EB%A1%9C%EB%B4%87%EA%B3%BC%20%EC%9E%91%EC%97%85%EC%97%90%20%EB%A7%9E%EC%B6%94%EA%B8%B0/)
- [실습 4편 Embodied Reasoning을 로봇 행동으로 연결하기](%EC%8B%A4%EC%8A%B5%204%ED%8E%B8%20Embodied%20Reasoning%EC%9D%84%20%EB%A1%9C%EB%B4%87%20%ED%96%89%EB%8F%99%EC%9C%BC%EB%A1%9C%20%EC%97%B0%EA%B2%B0%ED%95%98%EA%B8%B0/)
- [실습 5편 미래 예측을 행동 생성과 검증에 연결하기](%EC%8B%A4%EC%8A%B5%205%ED%8E%B8%20%EB%AF%B8%EB%9E%98%20%EC%98%88%EC%B8%A1%EC%9D%84%20%ED%96%89%EB%8F%99%20%EC%83%9D%EC%84%B1%EA%B3%BC%20%EA%B2%80%EC%A6%9D%EC%97%90%20%EC%97%B0%EA%B2%B0%ED%95%98%EA%B8%B0/)
- [실습 6편 내 작업환경에 맞는 로봇과 시스템 설계](%EC%8B%A4%EC%8A%B5%206%ED%8E%B8%20%EB%82%B4%20%EC%9E%91%EC%97%85%ED%99%98%EA%B2%BD%EC%97%90%20%EB%A7%9E%EB%8A%94%20%EB%A1%9C%EB%B4%87%EA%B3%BC%20%EC%8B%9C%EC%8A%A4%ED%85%9C%20%EC%84%A4%EA%B3%84/)

## 용어집

[PDF 열기](용어집/피지컬AI_용어집_v11.pdf) · [HTML 파일 받기](https://raw.githubusercontent.com/engiengi/physical-ai-simulation/main/용어집/피지컬AI_용어집_v11.html)

## 코드 내려받기

실습_사전준비.pdf의 5절에 따라 Git으로 내려받으세요. 소스 압축본에는 `.git`과 3편의 `external/lerobot`·`external/LIBERO-plus` 내용이 들어 있지 않습니다. 압축본만 풀어서는 설치가 완성되지 않으며, `git submodule` 명령은 같은 배포 버전의 Git 체크아웃에서 실행합니다. 이미 준비한 환경은 외부 코드의 고정 버전과 파일을 대조해 재사용하세요.

API 키와 인증 토큰은 환경변수 또는 개인 설정 파일에 보관하세요.
