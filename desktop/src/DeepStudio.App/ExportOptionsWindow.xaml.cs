using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

internal sealed record ExportOptions(string Precision = "float32", int Opset = 17, bool DynamicBatch = false,
    bool Simplify = false, bool Fallback = false, bool ValidateImages = false, string? Validation = null,
    string? Calibration = null, int CalibrationCount = 16, int[]? Region = null, string? Merge = null);

public partial class ExportOptionsWindow : Window
{
    internal ExportOptions SelectedOptions { get; private set; }

    internal ExportOptionsWindow(ExportOptions current)
    {
        InitializeComponent();
        SelectedOptions = current;
        Precision.SelectedValue = current.Precision;
        Opset.Text = current.Opset.ToString();
        Dynamic.IsChecked = current.DynamicBatch;
        Simplify.IsChecked = current.Simplify;
        Fallback.IsChecked = current.Fallback;
        ValidateImages.IsChecked = current.ValidateImages;
        Validation.Text = current.Validation ?? "";
        Calibration.Text = current.Calibration ?? "";
        Count.Text = current.CalibrationCount.ToString();
        Merge.Text = current.Merge ?? "";
        if (current.Region is [var width, var height])
        {
            RegionW.Text = width.ToString();
            RegionH.Text = height.ToString();
        }
    }

    private void PickFolder(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFolderDialog();
        if (sender is Button { Tag: string name } && FindName(name) is TextBox field && picker.ShowDialog(this) == true)
            field.Text = picker.FolderName;
    }

    private void PickMerge(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "분할 체크포인트 (*.pt)|*.pt" };
        if (picker.ShowDialog(this) == true) Merge.Text = picker.FileName;
    }

    private void Accept(object sender, RoutedEventArgs e)
    {
        if (!int.TryParse(Opset.Text, out var opset) || opset is < 13 or > 23 ||
            !int.TryParse(Count.Text, out var count) || count is < 1 or > 500)
        {
            Note.Text = "ONNX opset은 13~23, 보정 이미지 수는 1~500으로 입력하세요.";
            return;
        }
        int[]? region = null;
        if (RegionW.Text.Length != 0 || RegionH.Text.Length != 0)
        {
            if (!int.TryParse(RegionW.Text, out var width) || !int.TryParse(RegionH.Text, out var height) || width < 1 || height < 1)
            {
                Note.Text = "판정 영역의 가로·세로는 1 이상의 정수입니다.";
                return;
            }
            region = [width, height];
        }
        var precision = (string)Precision.SelectedValue;
        string? Optional(TextBox field) => string.IsNullOrWhiteSpace(field.Text) ? null : field.Text.Trim();
        if (precision == "int8" && !Directory.Exists(Optional(Calibration)))
        {
            Note.Text = "INT8 보정용 이미지 폴더가 필요합니다.";
            return;
        }
        if (Optional(Validation) is string eval && !Directory.Exists(eval))
        {
            Note.Text = "실제 검증 폴더를 확인하세요.";
            return;
        }
        if (Optional(Merge) is string merge && (!File.Exists(merge) || precision != "float32" || Dynamic.IsChecked == true))
        {
            Note.Text = "분할 병합에는 두 번째 체크포인트와 고정 배치 FP32가 필요합니다.";
            return;
        }
        SelectedOptions = new(precision, opset, Dynamic.IsChecked == true, Simplify.IsChecked == true,
            precision == "float32" && Fallback.IsChecked == true, ValidateImages.IsChecked == true,
            Optional(Validation), Optional(Calibration), count, region, Optional(Merge));
        DialogResult = true;
    }
}
