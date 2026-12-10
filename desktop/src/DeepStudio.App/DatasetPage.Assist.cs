using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private void UpdateAssistControls(bool ready)
    {
        if (FindName("MaskAssistButton") is Button button)
            button.IsEnabled = ready && mask is not null;
    }

    private void OpenAnnotationAssist(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loading || WorkspaceBusy() || stroking || polygonPoints.Count != 0 ||
            mask is not { } editor || loadedImage is not { } image || ImageSource.Source is not BitmapSource original)
            return;
        if (Classes.SelectedItem is not Label label)
        {
            Note.Text = "먼저 후보 픽셀에 적용할 결함 클래스를 선택하세요.";
            return;
        }
        EndGridPick();
        string savedRevision = revision;
        long editRevision = editor.EditRevision;
        var dialog = new AnnotationAssistWindow(workspace, editor, original, loadedProject, loadedSplit, image.Path,
            savedRevision, label.Name, label.Swatch.Color) { Owner = Window.GetWindow(this) };
        if (dialog.ShowDialog() != true || dialog.Proposal is not { } proposal)
            return;
        if (!ReferenceEquals(mask, editor) || loadedImage?.Path != image.Path || revision != savedRevision ||
            editor.EditRevision != editRevision)
        {
            Note.Text = "원본 또는 정답이 변경되었습니다. 후보를 다시 계산하세요.";
            return;
        }
        if (editor.ApplyProposal(proposal, checked((byte)label.Id)))
        {
            RenderChanges();
            UpdateControls();
            Note.Text = "SAM2 후보를 적용했습니다. 한 번의 되돌리기로 취소할 수 있습니다.";
        }
    }
}
