use zed::settings::LspSettings;
use zed::{Command, Extension, LanguageServerId, Result, Worktree};
use zed_extension_api as zed;

struct MlirExtension;

impl MlirExtension {
    fn command_for_server(
        &self,
        language_server_id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<Command> {
        let server_id = language_server_id.as_ref();
        let settings = LspSettings::for_worktree(server_id, worktree)?;
        let binary_settings = settings.binary;

        let command = binary_settings
            .as_ref()
            .and_then(|binary| binary.path.clone())
            .or_else(|| worktree.which(server_id))
            .ok_or_else(|| {
                format!(
                    "Could not find `{server_id}`. Configure `lsp.{server_id}.binary.path` in Zed settings."
                )
            })?;

        let args = binary_settings
            .as_ref()
            .and_then(|binary| binary.arguments.clone())
            .unwrap_or_default();

        let env = binary_settings
            .and_then(|binary| binary.env)
            .map(|env| env.into_iter().collect())
            .unwrap_or_default();

        Ok(Command { command, args, env })
    }
}

impl Extension for MlirExtension {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<Command> {
        match language_server_id.as_ref() {
            "mlir-lsp-server" => self.command_for_server(language_server_id, worktree),
            other => Err(format!("unknown language server `{other}`")),
        }
    }
}

zed::register_extension!(MlirExtension);
