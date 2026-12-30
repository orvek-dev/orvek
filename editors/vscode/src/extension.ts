import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import {
  ClientCapabilities,
  Executable,
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
  StaticFeature,
} from "vscode-languageclient/node";

interface RunnablePayload {
  label?: string;
  kind?: string;
  args?: {
    workspaceRoot?: string;
    cargoArgs?: string[];
    cargoExtraArgs?: string[];
    executableArgs?: string[];
  };
}

let client: LanguageClient | undefined;
let extensionContext: vscode.ExtensionContext | undefined;
let launchedUntrusted = false;
let statusBarItem: vscode.StatusBarItem | undefined;
let outputChannel: vscode.OutputChannel | undefined;

const RA_COEXISTENCE_SUPPRESS_KEY = "rsym.suppressRaCoexistenceNotice";

/**
 * Advertises `rsym.runSingle` in `capabilities.experimental.commands.commands` so `rsym-lsp`
 * emits portable `rsym.runSingle` CodeLens commands without hardcoding `rust-analyzer.runSingle`.
 */
class RsymRunnableCommandFeature implements StaticFeature {
  fillClientCapabilities(capabilities: ClientCapabilities): void {
    const exp = (capabilities.experimental ?? {}) as Record<string, unknown>;
    const commandsCap = (exp.commands ?? {}) as Record<string, unknown>;
    const existing = Array.isArray(commandsCap.commands)
      ? (commandsCap.commands as string[])
      : [];
    if (!existing.includes("rsym.runSingle")) {
      commandsCap.commands = [...existing, "rsym.runSingle"];
    }
    exp.commands = commandsCap;
    capabilities.experimental = exp;
  }

  initialize(): void {
    // No dynamic server registration required.
  }

  getState(): { kind: "static" } {
    return { kind: "static" };
  }

  clear(): void {
    // Nothing to reset.
  }
}

function getConfig(scope?: vscode.ConfigurationScope): vscode.WorkspaceConfiguration {
  return vscode.workspace.getConfiguration("rsym", scope);
}

function buildInitializationOptions(includeEmptyLinkedProjects = false): Record<string, unknown> {
  const cfg = getConfig();
  const isTrusted = vscode.workspace.isTrusted;

  // Untrusted-by-default security boundary: never enable Cargo diagnostics or proc-macros
  // unless VS Code Workspace Trust is granted AND the user explicitly opted in.
  const trustWorkspace = isTrusted && cfg.get<boolean>("trustWorkspace", false);
  const rawDiag = cfg.get<string>("diagnostics", "off");
  const diagnostics: boolean | string = isTrusted
    ? rawDiag !== "off"
      ? rawDiag
      : trustWorkspace
        ? "check"
        : false
    : false;
  const procMacros = isTrusted && (cfg.get<boolean>("procMacros", false) || trustWorkspace);

  const target = cfg.get<string>("cargo.target", "").trim();
  const features = cfg.get<string[]>("cargo.features", []);
  const allFeatures = cfg.get<boolean>("cargo.allFeatures", false);
  const noDefaultFeatures = cfg.get<boolean>("cargo.noDefaultFeatures", false);
  const rawLinked = cfg.get<unknown>("linkedProjects", []);
  const linkedProjects = Array.isArray(rawLinked)
    ? rawLinked
        .filter((entry): entry is string => typeof entry === "string")
        .map((entry) => entry.trim())
        .filter((entry) => entry.length > 0)
    : [];

  const opts: Record<string, unknown> = {
    trustWorkspace,
    diagnostics,
    syntaxDiagnostics: cfg.get<boolean>("syntaxDiagnostics", true),
    procMacros,
    inlayHints: {
      enabled: cfg.get<boolean>("inlayHints.enabled", true),
      parameterNames: cfg.get<boolean>("inlayHints.parameterNames", false),
    },
    outline: {
      mode: cfg.get<string>("outline.mode", "active"),
    },
    cargo: {
      target: target.length > 0 ? target : null,
      features,
      allFeatures,
      noDefaultFeatures,
    },
    idleGc: cfg.get<boolean>("idleGc", true),
    runnableCommand: "rsym.runSingle",
  };
  if (linkedProjects.length > 0 || includeEmptyLinkedProjects) {
    opts.linkedProjects = linkedProjects;
  }
  return opts;
}

function findBinaryOnPath(name: string): string | undefined {
  const envPath = process.env.PATH ?? "";
  const exts =
    process.platform === "win32"
      ? (process.env.PATHEXT ?? ".EXE;.CMD;.BAT").split(";")
      : [""];
  for (const dir of envPath.split(path.delimiter)) {
    if (!dir) {
      continue;
    }
    for (const ext of exts) {
      const candidate = path.join(dir, ext && !name.endsWith(ext) ? `${name}${ext}` : name);
      try {
        if (fs.statSync(candidate).isFile()) {
          return candidate;
        }
      } catch {
        // Ignore missing candidate.
      }
    }
  }
  return undefined;
}

function findBundledBinary(context?: vscode.ExtensionContext): string | undefined {
  if (!context) {
    return undefined;
  }
  const binName = process.platform === "win32" ? "rsym.exe" : "rsym";
  const candidate = context.asAbsolutePath(path.join("bin", binName));
  try {
    if (fs.statSync(candidate).isFile()) {
      return candidate;
    }
  } catch {
    // Universal fallback VSIX has no bundled binary.
  }
  return undefined;
}

function resolveServerExecutable(context?: vscode.ExtensionContext): Executable {
  const cfg = getConfig();
  const isTrusted = vscode.workspace.isTrusted;
  const explicitPath = isTrusted ? cfg.get<string>("server.path", "").trim() : "";
  const extraArgs = isTrusted ? cfg.get<string[]>("server.extraArgs", []) : [];
  const extraEnv = isTrusted ? cfg.get<Record<string, string>>("server.extraEnv", {}) : {};

  let command: string;
  let baseArgs: string[];

  if (explicitPath.length > 0) {
    command = explicitPath;
    const lower = path.basename(explicitPath).toLowerCase();
    baseArgs = lower === "rsym-lsp" || lower === "rsym-lsp.exe" ? [] : ["lsp"];
  } else {
    const bundledBin = findBundledBinary(context);
    if (bundledBin) {
      command = bundledBin;
      baseArgs = ["lsp"];
    } else {
      const rsymBin = findBinaryOnPath("rsym");
      if (rsymBin) {
        command = rsymBin;
        baseArgs = ["lsp"];
      } else {
        const rsymLspBin = findBinaryOnPath("rsym-lsp");
        if (rsymLspBin) {
          command = rsymLspBin;
          baseArgs = [];
        } else {
          command = "rsym";
          baseArgs = ["lsp"];
        }
      }
    }
  }

  // Hard process-level trust boundary: in untrusted workspaces always pass CLI overrides
  // that cannot be lifted by environment variables or live LSP configuration notifications.
  const trustArgs = isTrusted ? [] : ["--no-diagnostics", "--no-proc-macros"];

  return {
    command,
    args: [...baseArgs, ...trustArgs, ...extraArgs],
    options: {
      env: { ...process.env, ...extraEnv },
    },
  };
}

function formatFeatureBadge(): string {
  const cfg = getConfig();
  if (cfg.get<boolean>("cargo.allFeatures", false)) {
    return "all-features";
  }
  const feats = cfg.get<string[]>("cargo.features", []);
  if (feats.length === 1 && feats[0].toLowerCase() === "auto") {
    return "auto";
  }
  if (feats.length > 0) {
    const joined = feats.join(",");
    return joined.length > 20 ? `${joined.slice(0, 18)}…` : joined;
  }
  if (cfg.get<boolean>("cargo.noDefaultFeatures", false)) {
    return "no-default";
  }
  return "default";
}

function updateStatusBar(stateText?: string): void {
  if (!statusBarItem) {
    return;
  }
  const cfg = getConfig();
  const isTrusted = vscode.workspace.isTrusted;
  const diag = isTrusted ? cfg.get<string>("diagnostics", "off") : "off";
  const trust = isTrusted && cfg.get<boolean>("trustWorkspace", false);
  const effectiveDiag = diag !== "off" ? diag : trust ? "check" : "safe";
  const featBadge = formatFeatureBadge();

  statusBarItem.text = stateText
    ? `$(sync~spin) rsym: ${stateText}`
    : `$(zap) rsym (${featBadge} · ${effectiveDiag})`;
  statusBarItem.tooltip = new vscode.MarkdownString(
    [
      "**rsym** — Ultra-Low-Memory Rust LSP",
      `- Cargo features: \`${featBadge}\``,
      `- Diagnostics / trust: \`${effectiveDiag}\`${isTrusted ? "" : " (VS Code workspace untrusted)"}`,
      "",
      "Click to select features, configure diagnostics/trust, or reload the workspace index.",
    ].join("\n"),
  );
  statusBarItem.show();
}

function parseCargoFeaturesFromFile(manifestPath: string): string[] {
  try {
    const content = fs.readFileSync(manifestPath, "utf8");
    const features: string[] = [];
    let inFeatures = false;
    for (const rawLine of content.split(/\r?\n/)) {
      const line = rawLine.replace(/#.*$/, "").trim();
      if (!line) {
        continue;
      }
      if (line.startsWith("[")) {
        inFeatures = line === "[features]";
        continue;
      }
      if (!inFeatures) {
        continue;
      }
      const eq = line.indexOf("=");
      if (eq > 0) {
        const key = line.slice(0, eq).trim().replace(/^["']|["']$/g, "");
        if (key && key !== "default" && !features.includes(key)) {
          features.push(key);
        }
      }
    }
    return features;
  } catch {
    return [];
  }
}

function discoverWorkspaceFeatures(): string[] {
  const found = new Set<string>();
  const folders = vscode.workspace.workspaceFolders ?? [];
  for (const folder of folders) {
    const rootManifest = path.join(folder.uri.fsPath, "Cargo.toml");
    for (const f of parseCargoFeaturesFromFile(rootManifest)) {
      found.add(f);
    }
    const cratesDir = path.join(folder.uri.fsPath, "crates");
    try {
      for (const entry of fs.readdirSync(cratesDir, { withFileTypes: true })) {
        if (entry.isDirectory()) {
          const m = path.join(cratesDir, entry.name, "Cargo.toml");
          for (const f of parseCargoFeaturesFromFile(m)) {
            found.add(f);
          }
        }
      }
    } catch {
      // Optional crates/ subdirectory not present.
    }
  }
  return Array.from(found).sort();
}

async function selectFeaturesCommand(): Promise<void> {
  const cfg = getConfig();
  const discovered = discoverWorkspaceFeatures();
  const items: (vscode.QuickPickItem & { mode: string; feature?: string })[] = [
    {
      label: "$(symbol-property) Default Cargo Features",
      description: "Standard workspace defaults",
      mode: "default",
    },
    {
      label: "$(sparkle) Auto (`--features auto`)",
      description: "Auto-activate optional features on `default = []` crates",
      mode: "auto",
    },
    {
      label: "$(checklist) All Features (`--all-features`)",
      description: "Activate all workspace Cargo features",
      mode: "all",
    },
    {
      label: "$(edit) Enter Custom Features…",
      description: "Comma-separated feature names",
      mode: "custom",
    },
    ...discovered.map((f) => ({
      label: `$(tag) ${f}`,
      description: "Enable single workspace feature",
      mode: "single",
      feature: f,
    })),
  ];

  const picked = await vscode.window.showQuickPick(items, {
    title: "rsym: Select Active Cargo Features",
    placeHolder: "Choose Cargo feature configuration for indexing, diagnostics, and runnables",
  });
  if (!picked) {
    return;
  }

  const target = vscode.workspace.workspaceFolders?.length
    ? vscode.ConfigurationTarget.Workspace
    : vscode.ConfigurationTarget.Global;

  if (picked.mode === "default") {
    await cfg.update("cargo.allFeatures", false, target);
    await cfg.update("cargo.noDefaultFeatures", false, target);
    await cfg.update("cargo.features", [], target);
  } else if (picked.mode === "auto") {
    await cfg.update("cargo.allFeatures", false, target);
    await cfg.update("cargo.noDefaultFeatures", false, target);
    await cfg.update("cargo.features", ["auto"], target);
  } else if (picked.mode === "all") {
    await cfg.update("cargo.allFeatures", true, target);
    await cfg.update("cargo.noDefaultFeatures", false, target);
    await cfg.update("cargo.features", [], target);
  } else if (picked.mode === "single" && picked.feature) {
    await cfg.update("cargo.allFeatures", false, target);
    await cfg.update("cargo.features", [picked.feature], target);
  } else if (picked.mode === "custom") {
    const current = cfg.get<string[]>("cargo.features", []).join(", ");
    const raw = await vscode.window.showInputBox({
      title: "rsym: Custom Cargo Features",
      prompt: "Enter comma-separated Cargo feature names (leave empty for defaults)",
      value: current,
    });
    if (raw === undefined) {
      return;
    }
    const list = raw
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    await cfg.update("cargo.allFeatures", false, target);
    await cfg.update("cargo.features", list, target);
  }
  updateStatusBar();
}

async function configureTrustAndDiagnosticsCommand(): Promise<void> {
  if (!vscode.workspace.isTrusted) {
    const choice = await vscode.window.showWarningMessage(
      "VS Code Workspace Trust is required before enabling Cargo diagnostics (`build.rs`) or proc-macros in rsym.",
      "Manage Workspace Trust",
    );
    if (choice === "Manage Workspace Trust") {
      await vscode.commands.executeCommand("workbench.trust.manage");
    }
    return;
  }

  const picked = await vscode.window.showQuickPick(
    [
      {
        label: "$(shield) Safe Mode (Untrusted Default)",
        description: "Pure-Rust navigation + syntax diagnostics only (no build.rs / proc-macros)",
        mode: "off",
      },
      {
        label: "$(check) Enable `cargo check` Diagnostics",
        description: "Lock-isolated `cargo check` into target/rsym-check",
        mode: "check",
      },
      {
        label: "$(lightbulb) Enable `cargo clippy` Diagnostics",
        description: "Lock-isolated `cargo clippy` into target/rsym-check",
        mode: "clippy",
      },
      {
        label: "$(verified) Trust Workspace (`cargo check` + Proc-Macros)",
        description: "Enable diagnostics and load compiled proc-macro dylibs from target/",
        mode: "trust",
      },
    ],
    {
      title: "rsym: Workspace Trust & Diagnostics",
      placeHolder: "Choose execution trust level for this workspace",
    },
  );
  if (!picked) {
    return;
  }

  const cfg = getConfig();
  const target = vscode.workspace.workspaceFolders?.length
    ? vscode.ConfigurationTarget.Workspace
    : vscode.ConfigurationTarget.Global;

  if (picked.mode === "off") {
    await cfg.update("trustWorkspace", false, target);
    await cfg.update("diagnostics", "off", target);
    await cfg.update("procMacros", false, target);
  } else if (picked.mode === "check") {
    await cfg.update("trustWorkspace", false, target);
    await cfg.update("diagnostics", "check", target);
  } else if (picked.mode === "clippy") {
    await cfg.update("trustWorkspace", false, target);
    await cfg.update("diagnostics", "clippy", target);
  } else if (picked.mode === "trust") {
    await cfg.update("trustWorkspace", true, target);
    await cfg.update("diagnostics", "check", target);
    await cfg.update("procMacros", true, target);
  }
  updateStatusBar();
}

async function runSingleCommand(runnable?: RunnablePayload): Promise<void> {
  if (!runnable?.args?.cargoArgs || runnable.args.cargoArgs.length === 0) {
    void vscode.window.showWarningMessage("rsym.runSingle called without runnable arguments.");
    return;
  }
  const cwd =
    runnable.args.workspaceRoot ??
    vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  const allArgs = [
    ...runnable.args.cargoArgs,
    ...(runnable.args.cargoExtraArgs ?? []),
  ];
  if (runnable.args.executableArgs && runnable.args.executableArgs.length > 0) {
    if (!allArgs.includes("--")) {
      allArgs.push("--");
    }
    allArgs.push(...runnable.args.executableArgs);
  }

  const scopeFolder = cwd
    ? vscode.workspace.getWorkspaceFolder(vscode.Uri.file(cwd))
    : undefined;
  const scope: vscode.WorkspaceFolder | vscode.TaskScope =
    scopeFolder ?? vscode.TaskScope.Workspace;
  const label = runnable.label ?? `cargo ${allArgs[0]}`;

  // Use ProcessExecution (never shell interpolation) to prevent command injection.
  const execution = new vscode.ProcessExecution("cargo", allArgs, cwd ? { cwd } : undefined);
  const task = new vscode.Task(
    { type: "cargo", command: allArgs[0] },
    scope,
    label,
    "rsym",
    execution,
    ["$rustc"],
  );
  await vscode.tasks.executeTask(task);
}

async function statusBarMenuCommand(): Promise<void> {
  const picked = await vscode.window.showQuickPick(
    [
      { label: "$(tag) Select Cargo Features…", cmd: "rsym.selectFeatures" },
      {
        label: "$(shield) Configure Diagnostics & Workspace Trust…",
        cmd: "rsym.enableWorkspaceTrust",
      },
      { label: "$(refresh) Reload Workspace Index", cmd: "rsym.reloadWorkspace" },
      { label: "$(debug-restart) Restart rsym Language Server", cmd: "rsym.restartServer" },
    ],
    { title: "rsym Actions" },
  );
  if (picked) {
    await vscode.commands.executeCommand(picked.cmd);
  }
}

async function startLanguageClient(): Promise<void> {
  launchedUntrusted = !vscode.workspace.isTrusted;
  const executable = resolveServerExecutable(extensionContext);
  const serverOptions: ServerOptions = {
    run: executable,
    debug: executable,
  };
  // Do NOT pass `synchronize: { configurationSection: "rsym" }`: raw VS Code config sync
  // bypasses workspace-trust filtering on `workspace/didChangeConfiguration`. Instead we
  // push trust-filtered settings explicitly in `onDidChangeConfiguration`.
  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: "file", language: "rust" }],
    initializationOptions: buildInitializationOptions(),
    outputChannel,
  };

  client = new LanguageClient("rsym", "rsym Language Server", serverOptions, clientOptions);
  client.registerFeature(new RsymRunnableCommandFeature());

  updateStatusBar("starting…");
  try {
    await client.start();
    updateStatusBar();
  } catch (err) {
    updateStatusBar("stopped");
    const msg = err instanceof Error ? err.message : String(err);
    void vscode.window.showErrorMessage(
      `Failed to start rsym language server (${executable.command}): ${msg}. Ensure \`rsym\` is installed and on PATH, or set \`rsym.server.path\`.`,
    );
  }
}

async function restartServer(): Promise<void> {
  if (client) {
    const old = client;
    client = undefined;
    await old.stop();
  }
  await startLanguageClient();
}

function maybePromptRustAnalyzerCoexistence(context: vscode.ExtensionContext): void {
  if (context.globalState.get<boolean>(RA_COEXISTENCE_SUPPRESS_KEY, false)) {
    return;
  }
  const raExt = vscode.extensions.getExtension("rust-lang.rust-analyzer");
  if (!raExt) {
    return;
  }
  void vscode.window
    .showInformationMessage(
      "Both rsym and rust-analyzer are installed. To avoid duplicate hovers, completions, and diagnostics, consider disabling rust-analyzer for this workspace.",
      "Manage Extensions",
      "Don't Show Again",
    )
    .then(async (choice) => {
      if (choice === "Manage Extensions") {
        await vscode.commands.executeCommand(
          "workbench.extensions.search",
          "@installed rust-lang.rust-analyzer",
        );
      } else if (choice === "Don't Show Again") {
        await context.globalState.update(RA_COEXISTENCE_SUPPRESS_KEY, true);
      }
    });
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  extensionContext = context;
  outputChannel = vscode.window.createOutputChannel("rsym Language Server");
  context.subscriptions.push(outputChannel);

  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 10);
  statusBarItem.command = "rsym._statusBarMenu";
  context.subscriptions.push(statusBarItem);

  // Note: `rsym.reloadWorkspace`, `rsym.retryIndex`, and `rsym.enableFeature` are advertised by
  // `rsym-lsp` in `executeCommandProvider.commands` and automatically registered/forwarded by
  // `vscode-languageclient` — do NOT duplicate-register them here.
  context.subscriptions.push(
    {
      dispose: () => {
        void client?.stop();
      },
    },
    vscode.commands.registerCommand("rsym._statusBarMenu", statusBarMenuCommand),
    vscode.commands.registerCommand("rsym.runSingle", runSingleCommand),
    vscode.commands.registerCommand("rsym.selectFeatures", selectFeaturesCommand),
    vscode.commands.registerCommand("rsym.enableWorkspaceTrust", configureTrustAndDiagnosticsCommand),
    vscode.commands.registerCommand("rsym.restartServer", () => restartServer()),
    vscode.workspace.onDidChangeConfiguration(async (ev) => {
      if (!ev.affectsConfiguration("rsym")) {
        return;
      }
      updateStatusBar();
      if (
        vscode.workspace.isTrusted &&
        (ev.affectsConfiguration("rsym.server.path") ||
          ev.affectsConfiguration("rsym.server.extraArgs") ||
          ev.affectsConfiguration("rsym.server.extraEnv"))
      ) {
        const answer = await vscode.window.showInformationMessage(
          "rsym server launch settings changed. Restart the rsym language server?",
          "Restart",
        );
        if (answer === "Restart") {
          await restartServer();
        }
        return;
      }
      if (client) {
        const linkedChanged = ev.affectsConfiguration("rsym.linkedProjects");
        await client.sendNotification("workspace/didChangeConfiguration", {
          settings: buildInitializationOptions(linkedChanged),
        });
      }
    }),
    vscode.workspace.onDidGrantWorkspaceTrust(async () => {
      updateStatusBar();
      if (launchedUntrusted) {
        await restartServer();
      } else if (client) {
        await client.sendNotification("workspace/didChangeConfiguration", {
          settings: buildInitializationOptions(),
        });
      }
    }),
  );

  await startLanguageClient();
  maybePromptRustAnalyzerCoexistence(context);
}

export async function deactivate(): Promise<void> {
  if (client) {
    await client.stop();
    client = undefined;
  }
}
