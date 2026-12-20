; F5-TTS 语音编辑 —— Inno Setup 安装脚本
; 构建顺序：build_exe.bat（PyInstaller 生成 dist\F5SpeechEdit）→ 本脚本打包成安装程序
; 说明：
;   - 安装包只带界面壳（PySide6 + 程序源码 + ffmpeg），不再内置 PyTorch 等数 GB 运行时；
;   - 运行环境在首次使用时于“运行环境”页按需在线安装（<安装目录>\runtime）；
;   - 模型权重下载在 %LOCALAPPDATA%\F5SpeechEdit\models，卸载不会删除。

#define MyAppName "F5-TTS 语音编辑"
#define MyAppNameEn "F5-TTS Speech Edit"
#define MyAppVersion "1.3.4"
#define MyAppPublisher "F5SpeechEdit"
#define MyAppExeName "F5SpeechEdit.exe"
#define MyAppId "{{7E4C1F52-9C3A-4B7D-9E21-8A5F6D3C2B10}"

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
VersionInfoVersion={#MyAppVersion}
VersionInfoDescription={#MyAppName} 安装程序
DefaultDirName={autopf}\F5SpeechEdit
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; 默认按当前用户安装（不弹 UAC）；运行环境也装在安装目录里，需要当前用户可写
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
OutputDir=..\dist\installer
OutputBaseFilename=F5SpeechEdit-Setup-{#MyAppVersion}
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=yes
RestartApplications=no
AllowNoIcons=yes
LicenseFile=..\LICENSE

[Languages]
; 简体中文语言文件随仓库放在 installer/ 下（Inno 6 默认不带）
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："; Flags: checkedonce
Name: "installruntime"; Description: "安装完成后打开运行环境安装页（需联网；CUDA 版约 5–7 GB，CPU 版约 2–3 GB）"; GroupDescription: "运行环境："; Flags: unchecked

[InstallDelete]
; 1.2.x 把 PyTorch / F5-TTS 等依赖打在 _internal 里（约 4 GB）；升级时清掉，避免残留
Type: filesandordirs; Name: "{app}\_internal"
; 流水线源码副本每次升级都替换
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\__pycache__"

[Files]
Source: "..\dist\F5SpeechEdit\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; 流水线源码：由独立运行环境的 Python 以 python -m app.pipeline 执行
Source: "..\app\*.py"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "..\main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements-runtime.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
; isreadme 要求 .txt 扩展名，这里改名为 README.txt 并在安装完成后询问是否查看
Source: "..\README.md"; DestDir: "{app}"; DestName: "README.txt"; Flags: ignoreversion isreadme
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Comment: "{#MyAppNameEn}"
Name: "{group}\模型与运行环境"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--setup-runtime"; WorkingDir: "{app}"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Parameters: "--setup-runtime"; Description: "打开运行环境安装页"; Tasks: installruntime; Flags: nowait postinstall skipifsilent
Filename: "{app}\{#MyAppExeName}"; Description: "启动 {#MyAppName}"; Tasks: not installruntime; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\*.log"
; 运行环境在安装目录里，卸载时一并清理（模型仍在用户数据目录，保留以便重装后免下载）
Type: filesandordirs; Name: "{app}\runtime"
; 流水线源码副本与运行时生成的 __pycache__
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\__pycache__"
; 旧版本把运行环境放在用户数据目录，卸载时顺手清理残留
Type: filesandordirs; Name: "{localappdata}\F5SpeechEdit\runtime"

[Code]
// 卸载时提示模型缓存的位置，避免用户误以为没卸干净
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  CacheDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    CacheDir := ExpandConstant('{localappdata}\F5SpeechEdit\models');
    if DirExists(CacheDir) then
      MsgBox('模型权重仍保留在：' + #13#10 + CacheDir + #13#10#13#10 +
             '重新安装后可直接复用，无需再次下载。如不再使用，可手动删除该文件夹。',
             mbInformation, MB_OK);
  end;
end;
