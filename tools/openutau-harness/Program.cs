// Headless driver for OpenUtau.Core: decode archive names exactly as the installer
// does, and render USTX projects through the real phonemizer/renderer/wavtool path.
using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using OpenUtau.Core;
using OpenUtau.Core.Ustx;
using OpenUtau.Classic;
using SharpCompress.Archives;
using SharpCompress.Common;
using SharpCompress.Readers;

class Pump : SynchronizationContext {
    readonly BlockingCollection<(SendOrPostCallback, object)> q = new();
    public override void Post(SendOrPostCallback d, object s) => q.Add((d, s));
    public override void Send(SendOrPostCallback d, object s) => d(s);
    public void RunUntil(Func<bool> done, TimeSpan timeout) {
        var end = DateTime.UtcNow + timeout;
        while (!done()) {
            if (DateTime.UtcNow > end) throw new TimeoutException();
            if (q.TryTake(out var w, 50)) w.Item1(w.Item2);
        }
    }
}

class Counter : ICmdSubscriber {
    public int Phonemized;
    public int Errors;
    public void OnNext(UCommand cmd, bool isUndo) {
        if (cmd is PhonemizedNotification) Interlocked.Increment(ref Phonemized);
        if (cmd is ErrorMessageNotification e) {
            Interlocked.Increment(ref Errors);
            Console.Error.WriteLine("ERROR: " + e.message + " " + e.e);
        }
    }
}

static class Program {
    static int Main(string[] args) {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        if (args.Length >= 2 && args[0] == "decode") return Decode(args[1], args.Length > 2 ? args[2] : "utf-8");
        if (args.Length == 3 && args[0] == "render") return Render(args[1], args[2]);
        if (args.Length >= 3 && args[0] == "install") return Install(args[1], args[2], args.Length > 3 ? args[3] : "utf-8", args.Length > 4 ? args[4] : "utf-8");
        if (args.Length == 1 && args[0] == "check") return Check();
        Console.Error.WriteLine("Usage: decode <zip> [encoding] | render <ustx> <wav> | install <zip> <directory> [filename-encoding] [text-encoding] | check");
        return 2;
    }

    // Same ReaderOptions as VoicebankInstaller.Install (0.1.539).
    static int Decode(string zip, string enc) {
        var opts = new ReaderOptions { ArchiveEncoding = new ArchiveEncoding { Forced = Encoding.GetEncoding(enc) } };
        using var archive = ArchiveFactory.Open(zip, opts);
        foreach (var e in archive.Entries) Console.WriteLine(e.Key);
        return 0;
    }

    // Invoke the actual installer with the caller's selected encodings.
    static int Install(string zip, string basePath, string archiveEnc, string textEnc) {
        var inst = new VoicebankInstaller(basePath, (p, s) => { }, Encoding.GetEncoding(archiveEnc), Encoding.GetEncoding(textEnc));
        inst.Install(zip, "utau");
        return 0;
    }

    // Load every singer the way the app does and report what resolves.
    static int Check() {
        SingerManager.Inst.Initialize();
        SingerManager.Inst.InitializationTask.Wait();
        int singers = 0;
        int errors = 0;
        foreach (var s in SingerManager.Inst.Singers.Values.OfType<ClassicSinger>()) {
            singers++;
            s.EnsureLoaded();
            var otos = s.Otos.ToList();
            int missing = otos.Count(o => !System.IO.File.Exists(o.File));
            Console.WriteLine($"singer '{s.Id}' name='{s.Name}' found={s.Found} loaded={s.Loaded} otos={otos.Count} wav-missing={missing} distinct-wavs={otos.Select(o => o.File).Distinct().Count()} singer-errors={s.Errors.Count}");
            foreach (var e in s.Errors.Take(3)) Console.WriteLine("  singer error: " + e);
            foreach (var o in otos.Take(2)) Console.WriteLine($"  e.g. {o.Alias} -> {System.IO.Path.GetFileName(o.File)} off={o.Offset} con={o.Consonant} cut={o.Cutoff} pre={o.Preutter} ovl={o.Overlap}");
            var checker = new VoicebankErrorChecker(s.Location, s.BasePath);
            checker.Check();
            Console.WriteLine($"  error checker: {checker.Errors.Count} errors, {checker.Infos.Count} infos");
            foreach (var e in checker.Errors.Take(3)) Console.WriteLine("  " + e);
            errors += missing + s.Errors.Count + checker.Errors.Count;
            if (!s.Found || !s.Loaded || otos.Count == 0) errors++;
        }
        return singers > 0 && errors == 0 ? 0 : 1;
    }

    static int Render(string ustx, string outWav) {
        var pump = new Pump();
        SynchronizationContext.SetSynchronizationContext(pump);
        ToolsManager.Inst.Initialize();
        SingerManager.Inst.Initialize();
        SingerManager.Inst.InitializationTask.Wait();
        DocManager.Inst.Initialize();
        DocManager.Inst.PostOnUIThread = a => pump.Post(_ => a(), null);
        var counter = new Counter();
        DocManager.Inst.AddSubscriber(counter);
        Console.Error.WriteLine("singers: " + string.Join(" | ", SingerManager.Inst.Singers.Keys));
        var project = OpenUtau.Core.Format.Formats.ReadProject(new[] { ustx });
        DocManager.Inst.ExecuteCmd(new LoadProjectNotification(project));
        int parts = project.parts.OfType<UVoicePart>().Count();
        counter.Phonemized = 0;
        project.ValidateFull();
        var voiceParts = project.parts.OfType<UVoicePart>().Where(p => p.notes.Count > 0).ToList();
        if (voiceParts.Count == 0) {
            Console.Error.WriteLine("Project contains no voice notes.");
            return 1;
        }
        int last = -1; var stableSince = DateTime.UtcNow;
        pump.RunUntil(() => {
            int n = counter.Phonemized;
            if (n != last) { last = n; stableSince = DateTime.UtcNow; }
            bool all = voiceParts.All(p => p.phonemes.Count >= p.notes.Count(x => !x.OverlapError && x.Extends == null));
            return all && n > 0 && DateTime.UtcNow - stableSince > TimeSpan.FromSeconds(1);
        }, TimeSpan.FromMinutes(10));
        foreach (var t in project.tracks) Console.Error.WriteLine($"track {t.TrackNo}: singer={t.Singer?.Id} found={t.Singer?.Found} phonemizer={t.Phonemizer?.GetType().Name} renderer={t.RendererSettings.renderer} resampler={t.RendererSettings.resampler} wavtool={t.RendererSettings.wavtool}");
        int phon = project.parts.OfType<UVoicePart>().Sum(p => p.phonemes.Count);
        int missing = project.parts.OfType<UVoicePart>().Sum(p => p.phonemes.Count(ph => ph.Error || ph.oto == null));
        Console.Error.WriteLine($"parts {parts}, phonemes {phon}, phonemes without oto {missing}");
        if (phon == 0 || missing != 0 || counter.Errors != 0) return 1;
        var temporaryWav = Path.ChangeExtension(outWav, $"{Guid.NewGuid():N}.wav");
        try {
            var task = PlaybackManager.Inst.RenderMixdown(project, temporaryWav);
            pump.RunUntil(() => task.IsCompleted, TimeSpan.FromMinutes(30));
            task.GetAwaiter().GetResult();
            if (counter.Errors != 0 || !File.Exists(temporaryWav) || new FileInfo(temporaryWav).Length <= 44) {
                Console.Error.WriteLine("No successful render was produced.");
                return 1;
            }
            File.Move(temporaryWav, outWav, overwrite: true);
        } finally {
            File.Delete(temporaryWav);
        }
        Console.Error.WriteLine("rendered " + outWav);
        // Placement report: what OpenUtau actually did with each phoneme.
        var ta = project.timeAxis;
        foreach (var part in project.parts.OfType<UVoicePart>()) {
            foreach (var ph in part.phonemes) {
                Console.WriteLine(string.Join("\t", part.name, ph.Parent?.lyric, ph.phoneme, ph.oto?.Alias ?? "-",
                    ta.TickPosToMsPos(part.position + ph.Parent.position).ToString("F1"),
                    ta.TickPosToMsPos(part.position + ph.position).ToString("F1"),
                    ph.preutter.ToString("F1"), ph.overlap.ToString("F1"), ph.autoPreutter.ToString("F1"), ph.autoOverlap.ToString("F1"),
                    (ph.oto?.Preutter ?? 0).ToString("F1"), (ph.oto?.Overlap ?? 0).ToString("F1"), (ph.oto?.Consonant ?? 0).ToString("F1"),
                    ph.Error ? "ERROR" : "ok"));
            }
        }
        return 0;
    }
}
