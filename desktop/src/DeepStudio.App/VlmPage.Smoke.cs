namespace DeepStudio.App;

public partial class VlmPage
{
    internal int ModelCount => Model.Items.Count;

    internal async Task<bool> VerifyPreviewAsync(string image)
    {
        ImagePath.Text = image;
        await LoadPreviewAsync();
        return currentPath == image && Preview.Source is not null && imageWidth > 0 && imageHeight > 0;
    }
}
