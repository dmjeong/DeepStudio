using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelSettingsPage
{
    internal event Action<string>? InferenceRequested;

    private void FilterModels(object sender, TextChangedEventArgs e) => ApplyFilter();

    private void ApplyFilter()
    {
        if (ModelRows?.ItemsSource is null)
            return;
        var query = ModelFilter.Text.Trim();
        ModelRows.Items.Filter = value => value is ModelRow row &&
            $"{row.Name} {row.Id} {row.Runtime} {row.Task}".Contains(query, StringComparison.OrdinalIgnoreCase);
    }

    private void LinkedWeight(object sender, RoutedEventArgs e)
    {
        if (ModelRows.SelectedItem is not ModelRow model)
        {
            Message.Text = "모델 목록에서 항목을 선택하세요.";
            return;
        }
        var asset = weights.FirstOrDefault(item => item.Id == model.AssetId);
        if (asset is null)
        {
            Message.Text = $"{model.Name} · 카탈로그 가중치가 없습니다. 학습 설정에서 지원하는 시작 방식을 확인하세요.";
            return;
        }
        ShowAsset(asset);
        Message.Text = $"{model.Name} · {asset.Status}";
    }

    private void ShowAsset(WeightRow asset)
    {
        CatalogTabs.SelectedIndex = 1;
        WeightRows.SelectedItem = asset;
        WeightRows.ScrollIntoView(asset);
    }

    private void CheckDrop(object sender, DragEventArgs e)
    {
        e.Effects = workspace?.CanEdit == true && !loading && e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 }
            ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private async void DropModel(object sender, DragEventArgs e)
    {
        e.Handled = true;
        if (e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } files)
            await ImportAsync(files[0]);
        else
            Message.Text = "파일 한 개만 놓으세요. ONNX의 배포 설정은 같은 폴더에서 확인합니다.";
    }

    private async void AddModel(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        var picker = new OpenFileDialog
        {
            Title = "가져올 모델 · 설치 전 내용 확인",
            Filter = "모델 및 가중치|*.dvmodel;*.pt;*.pth;*.safetensors;*.tar;*.onnx;*.json;*.dvsenc|모든 파일|*.*"
        };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
            await ImportAsync(picker.FileName);
    }

    private async Task ImportAsync(string path, WeightRow? chosen = null)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        var owner = Window.GetWindow(this);
        try
        {
            if (!File.Exists(path))
                throw new FileNotFoundException("가져올 파일을 확인하세요.");
            if (Path.GetExtension(path).Equals(".dvmodel", StringComparison.OrdinalIgnoreCase))
            {
                await ImportPackAsync(path);
                return;
            }
            var asset = chosen ?? weights.FirstOrDefault(item => item.Name.Equals(
                Path.GetFileName(path), StringComparison.OrdinalIgnoreCase));
            var preview = await workspace.RunWorkspaceJobAsync(
                new { kind = "model_settings_job", action = "model_preview", path, asset_id = asset?.Id,
                      project_path = asset is null ? workspace.ProjectPath : null }, "모델 형식과 입력 정보 확인 중");
            var data = preview.Output;
            if (asset is not null)
            {
                ShowAsset(asset);
                var digest = Field(data, "digest");
                if (MessageBox.Show(owner, $"{asset.Id} · {asset.Name}\nSHA-256 · {digest}\n\n" +
                    "승인된 가중치로 등록합니다. 같은 사용자 가중치가 있으면 교체합니다.",
                    "사전학습 가중치 확인", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
                    return;
                await workspace.RunWorkspaceJobAsync(
                    new { kind = "model_settings_job", action = "weights_add", path, asset_id = asset.Id, digest },
                    "가중치 무결성 검사 및 등록 중");
                await ActivateAsync();
                CatalogChanged?.Invoke(this, EventArgs.Empty);
                Message.Text = $"{asset.Id} · 가중치 등록 완료";
                return;
            }
            var kind = Field(data, "kind");
            var info = kind == "encrypted" ? "암호화 모델 · 추론 화면에서 키를 지정하면 내용을 검증합니다." :
                $"{DisplayTask(Field(data, "task"))} · {Field(data, "backend")}\n" +
                $"입력 크기 {data.GetProperty("input_size")} · 채널 {data.GetProperty("channels")}\n" +
                "클래스 · " + string.Join(", ", data.GetProperty("classes").EnumerateArray().Take(20).Select(c => c.ToString()));
            if (kind == "checkpoint")
                info += $"\n저장된 재개 정보 · {data.GetProperty("resume_fields")}\n" +
                    "내보내기 탭에도 이 모델을 선택합니다. 학습 재개는 학습 탭에서 지원 여부를 확인하세요.";
            if (MessageBox.Show(owner, $"{Path.GetFileName(path)}\n{info}\n\n추론 화면에서 시험하시겠습니까?",
                "모델 확인", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
                return;
            if (kind == "checkpoint")
                workspace.SetExportCheckpoint(path);
            InferenceRequested?.Invoke(path);
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
    }

    private async Task ImportPackAsync(string path)
    {
        if (workspace is null)
            return;
        var preview = await workspace.RunWorkspaceJobAsync(
            new { kind = "model_settings_job", action = "pack_preview", path, trust_store = trustStore },
            "팩 서명과 실행 환경 확인 중");
        var data = preview.Output;
        var operations = string.Join(" · ", data.GetProperty("operations").EnumerateArray().Select(op => DisplayOperation(op.GetString())));
        var native = Field(data, "runtime") == "Windows";
        string info = $"{Field(data, "name")} · {Field(data, "version")} · {Field(data, "runtime")}\n" +
            $"발행자 {Field(data, "publisher")} · {Field(data, "license")}\n" +
            $"{DisplayTask(Field(data, "task"))} · {operations}\n" +
            $"입력 {data.GetProperty("input_size")} · 채널 {data.GetProperty("input_channels")}\n" +
            $"요구 환경 {data.GetProperty("requirements")}\n\n" +
            (native ? "IT가 승인한 코드를 사용자 권한으로 실행합니다. 예제 시험에 통과해야 활성화됩니다." :
                      "Docker 실행 시 엔진과 팩 이미지가 필요합니다.");
        if (MessageBox.Show(Window.GetWindow(this), info, "모델 팩 설치 확인",
                MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK)
            return;
        var result = await workspace.RunWorkspaceJobAsync(
            new { kind = "model_settings_job", action = "pack_install", path, trust_store = trustStore,
                  digest = Field(data, "digest") }, "팩 검증 및 설치 중");
        CatalogChanged?.Invoke(this, EventArgs.Empty);
        ModelFilter.Clear();
        await ActivateAsync();
        CatalogTabs.SelectedIndex = 0;
        string id = Field(result.Output, "id");
        var item = ModelRows.Items.OfType<ModelRow>().FirstOrDefault(row => row.Id == id);
        if (item is null)
            throw new InvalidOperationException("설치된 팩을 찾을 수 없습니다. 카탈로그 경고를 확인하세요.");
        ModelRows.SelectedItem = item;
        ModelRows.ScrollIntoView(item);
        Message.Text = $"{id} {Field(result.Output, "version")} 설치 완료 · 선택 팩 실행 및 관리에서 실행하세요.";
    }
}

public partial class ReviewPage
{
    internal void SelectImportedModel(string path)
    {
        Activate();
        keyPath = "";
        SelectModel(path);
        InputStatus.Text = (Path.GetExtension(path).Equals(".dvsenc", StringComparison.OrdinalIgnoreCase)
            ? "암호 키를 선택하세요. " : "") + (inputs.Length == 0
            ? "시험 이미지를 열어 주세요." : $"불러온 {inputs.Length}장으로 다시 검사할 수 있습니다.");
    }
}
