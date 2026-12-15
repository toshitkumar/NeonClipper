; Inno Setup 6 Script for NeonClipper Studio Windows Installer
[Setup]
AppName=NeonClipper Studio
AppVersion=1.0.0
AppPublisher=TechwithToshit
DefaultDirName={autopf}\NeonClipper Studio
DefaultGroupName=NeonClipper Studio
OutputDir=dist_installer
OutputBaseFilename=NeonClipperSetup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\NeonClipper\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\NeonClipper Studio"; Filename: "{app}\NeonClipper.exe"
Name: "{group}\Uninstall NeonClipper Studio"; Filename: "{uninstallexe}"
Name: "{autodesktop}\NeonClipper Studio"; Filename: "{app}\NeonClipper.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\NeonClipper.exe"; Description: "Launch NeonClipper Studio"; Flags: nowait postinstall skipifsilent
