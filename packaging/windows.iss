; The Windows installer (Inno Setup): for the person who runs it, no administrator needed.
#ifndef AppVersion
  #define AppVersion "0"
#endif
[Setup]
AppId={{6E1B52D0-6C0B-4E1C-9C25-7B7A0D2F4C11}
AppName=TubeTracker
AppVersion={#AppVersion}
AppPublisher=TubeTracker
DefaultDirName={localappdata}\Programs\TubeTracker
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=TubeTracker-Windows
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\TubeTracker.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"
[Files]
Source: "..\dist\TubeTracker\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{autoprograms}\TubeTracker"; Filename: "{app}\TubeTracker.exe"
Name: "{autodesktop}\TubeTracker"; Filename: "{app}\TubeTracker.exe"
[Run]
Filename: "{app}\TubeTracker.exe"; Description: "Open TubeTracker now"; Flags: nowait postinstall skipifsilent
