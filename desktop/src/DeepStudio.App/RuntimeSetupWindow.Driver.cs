using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows;
using Microsoft.Win32;
using Microsoft.Win32.SafeHandles;

namespace DeepStudio.App;

internal partial class RuntimeSetupWindow
{
    // Only a direct button click can reach this handler. Never call from provisioning.
    private async void LaunchDriver(object sender, RoutedEventArgs e)
    {
        if (busy) return;
        SetBusy(true);
        try
        {
            Status.Text = "IT 승인 드라이버 확인 중";
            var folder = DriverApproval.DirectoryPath();
            using var policy = DriverApproval.Open(folder, "approved.sha256");
            if (policy.Length is < 1 or > 512) throw new IOException("승인 파일 크기 오류");
            var bytes = new byte[policy.Length];
            policy.ReadExactly(bytes);
            var (name, expected) = DriverApproval.Parse(Encoding.ASCII.GetString(bytes));
            using var package = DriverApproval.Open(folder, name);
            var actual = Convert.ToHexString(await SHA256.HashDataAsync(package));
            if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
                throw new IOException("설치 파일이 IT 승인 SHA-256과 일치하지 않습니다.");

            // Keep both handles open without write/delete sharing through the UAC launch.
            var answer = MessageBox.Show(this,
                $"승인된 드라이버 설치 화면을 열까요?\n\n{package.Name}\nSHA-256\n{actual}\n\n" +
                "학습과 검사를 먼저 종료하세요. Windows 권한 요청 시 게시자가 NVIDIA인지 확인하세요. " +
                "재시작이 필요하면 설치 화면에서 나중에 다시 시작을 선택하세요.",
                "GPU 드라이버 수동 설치", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No);
            if (answer != MessageBoxResult.Yes)
            {
                Status.Text = "드라이버 설치를 취소했습니다.";
                return;
            }
            using var process = Process.Start(new ProcessStartInfo(package.Name)
            {
                WorkingDirectory = folder, UseShellExecute = true, Verb = "runas", WindowStyle = ProcessWindowStyle.Normal
            }) ?? throw new IOException("설치 화면을 열 수 없습니다.");
            Status.Text = "설치 프로그램을 실행했습니다. 완료 여부는 설치 화면에서 확인하세요.";
            Report.Text = "설치 완료 후 필요하면 직접 재부팅하세요. 앱을 다시 열고 자동 설정 재시도 후 연산 재검사를 실행하세요.";
        }
        catch (Win32Exception error) when (error.NativeErrorCode == 1223)
        {
            Status.Text = "Windows 권한 요청이 취소되었습니다.";
        }
        catch (Exception error)
        {
            Status.Text = "드라이버 설치를 시작하지 않았습니다.";
            Report.Text = $"GPU-02 · {error.Message}\nIT 담당자에게 Driver.ko.md에 따른 승인 파일 배치를 요청하세요. CPU 환경은 계속 사용할 수 있습니다.";
        }
        finally { SetBusy(false); }
    }
}

internal static class DriverApproval
{
    internal static (string File, string Digest) Parse(string line)
    {
        var match = Regex.Match(line, @"\A([0-9A-Fa-f]{64})  ([A-Za-z0-9][A-Za-z0-9_-]{0,120}(?:\.[A-Za-z0-9_-]+)*\.[Ee][Xx][Ee])(?:\r?\n)?\z",
            RegexOptions.CultureInvariant | RegexOptions.NonBacktracking);
        var name = match.Groups[2].Value;
        if (!match.Success || name.Length > 180 ||
            Regex.IsMatch(name, @"\A(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])\.", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
            throw new IOException("approved.sha256의 파일 이름 또는 해시 형식 오류");
        return (name, match.Groups[1].Value);
    }

    // Read the machine value without expanding any user-controlled environment variables.
    internal static string DirectoryPath()
    {
        using var machine = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, RegistryView.Registry64);
        using var settings = machine.OpenSubKey(@"SOFTWARE\Microsoft\Windows\CurrentVersion");
        if (settings?.GetValue("ProgramFilesDir", null, RegistryValueOptions.DoNotExpandEnvironmentNames) is not string root ||
            !Regex.IsMatch(root, @"\A[A-Za-z]:\\[^\\/:]+\z") || Path.GetFullPath(root) != root ||
            new DriveInfo(root[..3]).DriveType != DriveType.Fixed)
            throw new IOException("로컬 Program Files 경로를 확인할 수 없습니다.");
        foreach (var path in new[] { root, Path.Combine(root, "DeepStudio"), Path.Combine(root, "DeepStudio", "Drivers") })
        {
            var directory = new DirectoryInfo(path);
            if (!directory.Exists || directory.Attributes.HasFlag(FileAttributes.ReparsePoint))
                throw new IOException("IT 승인 폴더가 없거나 링크입니다.");
            CheckAccess(directory.GetAccessControl());
        }
        return Path.Combine(root, "DeepStudio", "Drivers");
    }

    internal static FileStream Open(string folder, string name)
    {
        if (Path.GetFileName(name) != name || name.Contains(':') || name is "." or "..")
            throw new IOException("승인 폴더의 파일명만 허용합니다.");
        var file = new FileInfo(Path.Combine(folder, name));
        if (!file.Exists || file.Attributes.HasFlag(FileAttributes.ReparsePoint))
            throw new IOException($"승인된 {name} 파일이 없거나 링크입니다.");
        CheckAccess(file.GetAccessControl());
        var stream = file.Open(FileMode.Open, FileAccess.Read, FileShare.Read);
        if (GetFileInformationByHandle(stream.SafeFileHandle, out var info) && info.Links == 1)
            return stream;
        stream.Dispose();
        throw new IOException("설치 파일의 단일 경로를 확인할 수 없습니다.");
    }

    private static bool Trusted(IdentityReference? id) => id?.Value is "S-1-5-18" or "S-1-5-32-544" or
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"; // TrustedInstaller

    private static void CheckAccess(FileSystemSecurity security)
    {
        // GENERIC_WRITE and GENERIC_ALL can appear in inherited access rules.
        const FileSystemRights mutate = (FileSystemRights)0x50000000 | FileSystemRights.Write | FileSystemRights.Delete |
            FileSystemRights.DeleteSubdirectoriesAndFiles | FileSystemRights.ChangePermissions | FileSystemRights.TakeOwnership;
        var acl = new RawSecurityDescriptor(security.GetSecurityDescriptorBinaryForm(), 0).DiscretionaryAcl;
        if (!Trusted(security.GetOwner(typeof(SecurityIdentifier))) || acl == null)
            throw new IOException("IT 관리자 소유 및 접근 제한이 필요합니다.");
        foreach (GenericAce ace in acl)
        {
            if (ace.AceFlags.HasFlag(AceFlags.InheritOnly)) continue;
            if (ace is not QualifiedAce rule)
                throw new IOException("경로의 접근 권한을 확인할 수 없습니다.");
            if (rule.AceQualifier == AceQualifier.AccessAllowed &&
                (rule.AccessMask & (int)mutate) != 0 && !Trusted(rule.SecurityIdentifier))
                throw new IOException("일반 계정에 쓰기 권한이 있는 설치 경로입니다.");
        }
    }

    // BY_HANDLE_FILE_INFORMATION is thirteen DWORDs. nNumberOfLinks is the eleventh.
    [StructLayout(LayoutKind.Explicit, Size = 52)]
    private struct FileInformation { [FieldOffset(40)] public uint Links; }

    [DllImport("kernel32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern bool GetFileInformationByHandle(SafeFileHandle file, out FileInformation info);
}
