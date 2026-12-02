import { File as ExpoFile, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { fetch as expoFetch } from 'expo/fetch';
import * as ImagePicker from 'expo-image-picker';
import { useVideoPlayer, VideoView } from 'expo-video';
import { useRef, useState } from 'react';
import {
  ActivityIndicator, Keyboard, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View,
} from 'react-native';
import Animated, { FadeInDown, ReduceMotion } from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';
import {
  describeAnalysisError, uploadForAnalysis, waitForAnalysisServer,
} from '@/api/analysis-connection';

type Issue = { title: string; explanation: string; cue?: string; timestamps_ms?: number[] };
type Analysis = {
  annotated_video_url: string;
  summary: { rep_count: number | null };
  notes: string[];
  reps: {
    index: number;
    metrics: Record<string, number | string | null>;
    flags: { message: string }[];
  }[];
  feedback?: { summary: string; strengths?: string[]; issues: Issue[] };
};

const apiDefault = process.env.EXPO_PUBLIC_API_URL ?? '';
const maxVideoBytes = 200 * 1024 * 1024;
const resultsEntrance = FadeInDown.duration(350).withInitialValues({ translateY: 12 })
  .reduceMotion(ReduceMotion.System);

function metricText(name: string, value: number | string | null) {
  if (value == null) return 'Unavailable';
  if (typeof value !== 'number') return value;
  if (name === 'depth_ratio') return `${Math.round(value * 100)}%`;
  if (name.endsWith('_deg')) return `${value}°`;
  if (name.endsWith('_ms')) return `${(value / 1000).toFixed(2)} s`;
  return String(value);
}

function Results({ analysis, videoUrl }: { analysis: Analysis; videoUrl: string }) {
  const player = useVideoPlayer(videoUrl);

  async function saveFeedback() {
    if (!analysis.feedback) return;

    const file = new ExpoFile(Paths.cache, 'formreplay-feedback.txt');
    file.create({ overwrite: true });
    await file.write(analysis.feedback.summary);
    await Sharing.shareAsync(file.uri);
  }

  return (
    <Animated.View style={styles.results} entering={resultsEntrance}>
      <View style={styles.resultHeader}>
        <Text style={styles.heading}>Your replay</Text>
        <Text style={styles.accent}>{analysis.summary.rep_count == null
          ? 'Count unavailable' : `${analysis.summary.rep_count} reps`}</Text>
      </View>
      <VideoView player={player} style={styles.player} nativeControls contentFit="contain" />
      {analysis.feedback && (
<Pressable
    accessibilityRole="button"
    style={styles.button}
    onPress={saveFeedback}
  >
    <Text style={styles.buttonText}>Save feedback</Text>
  </Pressable>
)}
      {analysis.summary.rep_count == null && analysis.notes.map((note) => (
        <Text key={note} style={styles.body}>{note}</Text>
      ))}
      {analysis.feedback && (
        <View style={styles.card}>
          <Text style={styles.heading}>Coaching</Text>
          <Text style={styles.body}>{analysis.feedback.summary}</Text>
          {analysis.feedback.issues.map((issue, index) => (
            <View key={index} style={styles.issue}>
              <Text style={styles.label}>{issue.title}</Text>
              <Text style={styles.body}>{issue.explanation}</Text>
              {!!issue.cue && <Text style={styles.body}>{issue.cue}</Text>}
              {!!issue.timestamps_ms?.length && (
                <View style={styles.chips}>
                  {issue.timestamps_ms.map((time, timeIndex) => (
                    <Pressable key={timeIndex} accessibilityRole="button"
                      accessibilityLabel={`Seek to ${(time / 1000).toFixed(1)} seconds`}
                      style={styles.chip} onPress={() => { player.currentTime = time / 1000; }}>
                      <Text style={styles.accent}>{(time / 1000).toFixed(1)} s</Text>
                    </Pressable>
                  ))}
                </View>
              )}
            </View>
          ))}
        </View>
      )}
      {analysis.reps.map((rep) => (
        <View style={styles.card} key={rep.index}>
          <Text style={styles.heading}>Rep {rep.index}</Text>
          {rep.flags.map((flag, index) => <Text style={styles.body} key={index}>{flag.message}</Text>)}
          {Object.entries(rep.metrics).map(([name, value]) => (
            <View key={name} style={styles.metric}>
              <Text style={styles.metricName}>{name.replace(/_(deg|ms)$/, '').replaceAll('_', ' ')}</Text>
              <Text style={styles.metricValue}>{metricText(name, value)}</Text>
            </View>
          ))}
        </View>
      ))}
    </Animated.View>
  );
}

export default function AnalyzeScreen() {
  const [exercise, setExercise] = useState('');
  const [apiUrl, setApiUrl] = useState(apiDefault);
  const [video, setVideo] = useState<ImagePicker.ImagePickerAsset>();
  const [progress, setProgress] = useState('');
  const busy = progress !== '';
  const [error, setError] = useState('');
  const [result, setResult] = useState<{ analysis: Analysis; videoUrl: string }>();
  const analyzing = useRef(false);
  const canAnalyze = !!exercise.trim() && !!video && !!apiUrl.trim() && !busy;

  async function chooseVideo() {
    setError('');
    try {
      const picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['videos'],
        allowsEditing: false,
      });
      if (picked.canceled) return;
      const asset = picked.assets[0];
      if (asset.fileSize && asset.fileSize > maxVideoBytes) {
        setError('Choose a video smaller than 200 MB.');
        return;
      }
      setVideo(asset);
      setResult(undefined);
    } catch {
      setError('Couldn’t open your video library. Try again.');
    }
  }

  async function analyze() {
    if (!canAnalyze || !video || analyzing.current) return;
    setError('');
    let base: URL;
    try {
      base = new URL(apiUrl.trim());
      if (!['https:', 'http:'].includes(base.protocol) || !base.hostname) throw new Error();
    } catch {
      setError('Enter a backend URL beginning with https:// or http://.');
      return;
    }

    analyzing.current = true;
    Keyboard.dismiss();
    setProgress('Checking analysis server…');
    setResult(undefined);
    try {
      const data = new FormData();
      data.append('exercise', exercise.trim());
      try {
        const file = Platform.OS === 'web' ? video.file : new ExpoFile(video.uri);
        if (!file || (file instanceof ExpoFile && !file.exists)) {
          setError('This video is no longer available. Choose it again from your library.');
          return;
        }
        data.append('video', file, video.fileName || file.name || 'lift.mp4');
      } catch {
        setError('Couldn’t read the selected video. Choose it again from your library.');
        return;
      }

      const upload = Platform.OS === 'web' ? fetch : expoFetch;
      const readinessError = await waitForAnalysisServer(
        upload, base.origin, () => setProgress('Waiting for the analysis server…'),
      );
      if (readinessError) {
        setError(readinessError);
        return;
      }

      setProgress('Uploading and analyzing video…');
      const result = await uploadForAnalysis(upload, base.origin, data);
      if ('error' in result) {
        setError(result.error);
        return;
      }
      const { response } = result;
      if (!response.ok) {
        if ([502, 503, 504].includes(response.status)) setProgress('Checking server after interruption…');
        setError(await describeAnalysisError(upload, base.origin, response));
        return;
      }
      const analysis: Analysis = await response.json();
      if (!analysis.annotated_video_url?.startsWith('/api/jobs/') || !analysis.summary) {
        throw new Error('Invalid response');
      }
      setResult({ analysis, videoUrl: `${base.origin}${analysis.annotated_video_url}` });
    } catch {
      setError('The server replied, but the analysis result couldn’t be opened. Try again.');
    } finally {
      analyzing.current = false;
      setProgress('');
    }
  }

  return (
    <SafeAreaView edges={['top', 'left', 'right']} style={styles.screen}>
      <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.scroll}>
        <View style={styles.content}>
          <View style={styles.header}>
            <Text accessibilityRole="header" style={styles.brand}>Analyze a lift</Text>
          </View>

          <View style={styles.card}>
            <Text style={styles.label}>Exercise</Text>
            <TextInput accessibilityLabel="Exercise name" placeholder="e.g. Shoulder press"
              placeholderTextColor="#939c95" maxLength={100} value={exercise}
              onChangeText={setExercise} editable={!busy} style={styles.input} />
            <Text style={styles.label}>Video</Text>
            <Pressable accessibilityRole="button" disabled={busy} onPress={chooseVideo} style={styles.picker}>
              <Text style={styles.pickTitle}>{video ? 'Change video' : 'Choose video'}</Text>
              <Text style={styles.body} numberOfLines={1}>{video
                ? video.fileName ?? video.file?.name ?? 'Video selected'
                : 'Select a short MP4 or MOV from your library.'}</Text>
                {video?.duration != null && (
                <Text style={styles.body}>
                  {Math.round(video.duration / 1000)} seconds
                </Text>
              )}
              {video?.duration != null && video.duration > 60000 && (
                <Text style={styles.body}>
                  Only the first 60 seconds will be analyzed.
                </Text>
              )}
            </Pressable>

            {!apiDefault && (
              <>
                <Text style={styles.label}>Backend URL</Text>
                <TextInput accessibilityLabel="Backend URL" value={apiUrl} onChangeText={setApiUrl}
                  editable={!busy} autoCapitalize="none" autoCorrect={false} keyboardType="url"
                  placeholder="https://your-service.onrender.com" placeholderTextColor="#939c95"
                  style={styles.input} />
              </>
            )}
            <Pressable accessibilityRole="button" accessibilityState={{ disabled: !canAnalyze, busy }}
              disabled={!canAnalyze} onPress={analyze} style={[styles.button, !canAnalyze && styles.disabled]}>
              {busy && <ActivityIndicator color="#121614" />}
              <Text style={styles.buttonText} accessibilityLiveRegion="polite">{progress || 'Analyze video'}</Text>
            </Pressable>
            {!!error && <Text accessibilityRole="alert" style={styles.error}>{error}</Text>}
          </View>
          {result && <Results analysis={result.analysis} videoUrl={result.videoUrl} />}
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#121614' },
  scroll: { paddingHorizontal: 22, paddingVertical: 26 },
  content: { width: '100%', maxWidth: 620, alignSelf: 'center', gap: 24 },
  header: { gap: 5 },
  brand: { color: '#f4f6ef', fontSize: 42, fontWeight: '800', letterSpacing: -2 },
  accent: { color: '#ddf78a', fontWeight: '700' },
  card: { backgroundColor: '#1c221f', borderRadius: 20, borderWidth: 1, borderColor: '#343e36', padding: 18, gap: 12 },
  label: { color: '#f4f6ef', fontSize: 15, fontWeight: '700' },
  input: { minHeight: 48, borderColor: '#465248', borderWidth: 1, borderRadius: 10, paddingHorizontal: 13,
    color: '#f4f6ef', backgroundColor: '#141916', fontSize: 16 },
  picker: { minHeight: 74, justifyContent: 'center', gap: 4, borderColor: '#667659', borderWidth: 1,
    borderStyle: 'dashed', borderRadius: 12, padding: 13 },
  pickTitle: { color: '#ddf78a', fontWeight: '700', fontSize: 16 },
  body: { color: '#b9c2b9', lineHeight: 21, fontSize: 14 },
  button: { marginTop: 4, minHeight: 52, borderRadius: 12, backgroundColor: '#ddf78a', justifyContent: 'center',
    alignItems: 'center', flexDirection: 'row', gap: 9 },
  disabled: { opacity: 0.5 },
  buttonText: { color: '#121614', fontSize: 16, fontWeight: '800' },
  error: { color: '#ffafad', lineHeight: 20 },
  results: { gap: 14 },
  resultHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  heading: { color: '#f4f6ef', fontSize: 20, fontWeight: '700', letterSpacing: -0.4 },
  player: { width: '100%', aspectRatio: 1, borderRadius: 14, backgroundColor: '#080a09' },
  issue: { borderTopWidth: 1, borderTopColor: '#343e36', paddingTop: 12, gap: 5 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 7 },
  chip: { backgroundColor: '#343e36', borderRadius: 8, paddingVertical: 8, paddingHorizontal: 12 },
  metric: { flexDirection: 'row', justifyContent: 'space-between', gap: 10 },
  metricName: { flex: 1, color: '#b9c2b9', textTransform: 'capitalize' },
  metricValue: { color: '#f4f6ef', fontVariant: ['tabular-nums'] },
});
